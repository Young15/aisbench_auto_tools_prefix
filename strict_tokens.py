"""Full chat length fitting and server-side token ID checks for multi-turn runs."""
from collections import Counter
from collections.abc import Mapping
import json
import logging


def prompt_target(turn, first, followup, output):
    """AISBench turn IDs start at zero."""
    return first + turn * (followup + output)


def fit_prompt(tokenizer, messages, target, template_kwargs):
    """Change only the last user text, measuring the complete rendered prompt."""
    if not messages or messages[-1]["role"] != "user":
        raise ValueError("Strict mode requires a final user message")

    def render():
        rendered = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, **template_kwargs)
        return rendered["input_ids"] if isinstance(rendered, Mapping) else rendered

    return _fit_user_text(tokenizer, messages[-1], target, render)


def fit_token_suffix(tokenizer, current, target, template_kwargs, last_token):
    """Render only the separator, new user message and next generation prompt.

    A synthetic assistant marker locates the exact template boundary without
    decoding or re-rendering any generated tokens from the actual session.
    """
    marker = "AISBENCH_PREVIOUS_ASSISTANT_END"
    messages = [dict(role="user", content="x"), dict(role="assistant", content=marker), current]

    def render():
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **template_kwargs)
        if text.count(marker) != 1:
            raise ValueError("无法在聊天模板中定位历史回答边界，不能安全拼接原始 ID")
        suffix = text.split(marker, 1)[1]
        ids = tokenizer.encode(suffix, add_special_tokens=False)
        # Some chat templates close the assistant with the model EOS token.
        if ids and ids[0] == last_token == getattr(tokenizer, "eos_token_id", None):
            return ids[1:]
        return ids

    return _fit_user_text(tokenizer, current, target, render)


def _fit_user_text(tokenizer, current, target, render):
    text = current["content"]

    def measure(candidate):
        current["content"] = candidate
        return render()

    initial = measure(text)
    size = len(initial)
    if size == target:
        return initial
    ids = tokenizer.encode(text, add_special_tokens=False)
    # Re-render after each edit: decoding, whitespace stripping and merges at
    # template boundaries can change the number of tokens.
    cut = min(len(ids), len(ids) + target - size)
    cut = max(1, cut)
    for _ in range(12):
        candidate = text if cut == len(ids) else tokenizer.decode(
            ids[:cut], clean_up_tokenization_spaces=False).rstrip("\ufffd")
        if candidate.strip():
            rendered = measure(candidate)
            remaining = target - len(rendered)
            if remaining == 0:
                return rendered
            if remaining > 0:
                for pad in (" x", " 1", "."):
                    rendered = measure(candidate + pad * remaining)
                    if len(rendered) == target:
                        return rendered
            cut -= max(1, -remaining)
        else:
            cut -= 1
        if cut < 1:
            break
    raise ValueError(f"无法将完整 prompt 调整到 {target} tokens，请检查模板、历史长度及输入预算")


def valid_ids(ids):
    return isinstance(ids, list) and all(type(i) is int and i >= 0 for i in ids)


class TokenTrace:
    """Accumulate one vLLM response, including the initial and final SSE chunks."""

    def __init__(self):
        self.prompt = None
        self.generated = []
        self.usage = {}

    def observe(self, data):
        self._observe_prompt(data.get("prompt_token_ids"))
        for choice in data.get("choices", []):
            # vLLM puts prompt IDs on the choice for /v1/completions.
            self._observe_prompt(choice.get("prompt_token_ids"))
            delta = choice.get("token_ids")
            if delta is not None and self.generated is not None:
                if not valid_ids(delta) or choice.get("index", 0) != 0:
                    self.generated = None
                else:
                    self.generated.extend(delta)
        if isinstance(data.get("usage"), dict):
            self.usage = data["usage"]

    def _observe_prompt(self, prompt):
        if prompt is not None:
            if not valid_ids(prompt) or (self.prompt is not None and prompt != self.prompt):
                self.prompt = []
            else:
                self.prompt = prompt

    def check(self, target, output_len, previous):
        prompt_count = self.usage.get("prompt_tokens")
        output_count = self.usage.get("completion_tokens")
        errors = []
        for field, count, ids, expected in (
            ("prompt", prompt_count, self.prompt, target),
            ("completion", output_count, self.generated, output_len),
        ):
            if type(count) is not int or count != expected:
                errors.append(f"usage.{field}_tokens={count!r}, expected {expected}")
            if not ids or len(ids) != expected:
                errors.append(f"{field} token IDs: got {len(ids or [])}, expected {expected} "
                              "(check return_token_ids and proxy)")
        matched = None
        if previous is not None:
            if previous and self.prompt:
                matched = next((i for i, (a, b) in enumerate(zip(previous, self.prompt)) if a != b),
                               min(len(previous), len(self.prompt)))
                if matched != len(previous):
                    errors.append(f"history first mismatch at token index {matched} (zero-based)")
            else:
                errors.append("missing token IDs for history check")
        return dict(target=target, prompt_tokens=prompt_count, completion_tokens=output_count,
                    history_tokens=len(previous) if previous is not None else None,
                    matched_tokens=matched, errors=errors)


def verify_run(path, stats, first, followup, output):
    """Fail closed if AISBench returns success but drops a row or a validation."""
    turns = Counter()
    seen = set()
    failures = 0
    with path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            uid, turn = row.get("uuid"), row.get("turn_id")
            if not uid or type(turn) is not int or turn < 0 or (uid, turn) in seen:
                raise RuntimeError(f"严格校验发现无效或重复的会话轮次 {uid}/{turn}")
            seen.add((uid, turn))
            turns[turn] += 1
            check = (row.get("extra_perf_data") or {}).get("strict_tokens") or {}
            target = prompt_target(turn, first, followup, output)
            history = target - followup if turn else None
            if (row.get("success") is not True or check.get("errors") != []
                    or check.get("prompt_tokens") != target or check.get("completion_tokens") != output
                    or check.get("history_tokens") != history or check.get("matched_tokens") != history):
                failures += 1
                if failures <= 10:
                    logging.error("Strict token check FAILED session=%s turn=%d expected=%d details=%s",
                                  uid, turn + 1, target, check or "missing validation")
    if (len(seen) != stats["expected_requests"] or turns[0] != stats["sessions"]
            or any(turn and (uid, turn - 1) not in seen for uid, turn in seen)):
        raise RuntimeError(f"严格校验的会话或轮次不完整，实际 {len(seen)} 条，预期 {stats['expected_requests']} 条")
    if failures:
        raise RuntimeError(f"严格 token 校验失败 {failures}/{len(seen)}，请检查 {path}")
    for turn, count in sorted(turns.items()):
        target = prompt_target(turn, first, followup, output)
        logging.info("Strict token check PASS turn=%d requests=%d prompt=%d output=%d history=%s",
                     turn + 1, count, target, output, target - followup if turn else "N/A")
