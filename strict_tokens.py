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
    current = messages[-1]
    text = current["content"]

    def measure(candidate):
        current["content"] = candidate
        rendered = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, **template_kwargs)
        return len(rendered["input_ids"] if isinstance(rendered, Mapping) else rendered)

    size = measure(text)
    if size == target:
        return
    ids = tokenizer.encode(text, add_special_tokens=False)
    # Re-render after each edit: decoding, whitespace stripping and merges at
    # template boundaries can change the number of tokens.
    cut = min(len(ids), len(ids) + target - size)
    cut = max(1, cut)
    for _ in range(12):
        candidate = text if cut == len(ids) else tokenizer.decode(
            ids[:cut], clean_up_tokenization_spaces=False).rstrip("\ufffd")
        if candidate.strip():
            remaining = target - measure(candidate)
            if remaining == 0:
                return
            if remaining > 0:
                for pad in (" x", " 1", "."):
                    if measure(candidate + pad * remaining) == target:
                        return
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
        prompt = data.get("prompt_token_ids")
        if prompt is not None:
            self.prompt = prompt if valid_ids(prompt) else None
        for choice in data.get("choices", []):
            delta = choice.get("token_ids")
            if delta is not None and self.generated is not None:
                if not valid_ids(delta) or choice.get("index", 0) != 0:
                    self.generated = None
                else:
                    self.generated.extend(delta)
        if isinstance(data.get("usage"), dict):
            self.usage = data["usage"]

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
