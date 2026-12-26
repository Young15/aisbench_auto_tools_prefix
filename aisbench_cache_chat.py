"""AISBench chat adapter that keeps per-request usage in the performance details."""
import asyncio
from contextvars import ContextVar
from urllib.parse import urljoin

from ais_bench.benchmark.models import VLLMCustomAPIChat
from transformers import AutoTokenizer

from strict_tokens import TokenTrace, fit_prompt, fit_token_suffix, prompt_target


# MultiTurnGenInferencer runs all turns of one conversation in one async task.
_history = ContextVar("strict_chat_history")


class TurnIntervalChat(VLLMCustomAPIChat):
    """Pause the current session before each follow-up, outside HTTP timing and retries."""

    def __init__(self, *, turn_interval=0.0, **kwargs):
        super().__init__(**kwargs)
        self.turn_interval = turn_interval

    async def stream_infer(self, request_body, output):
        """Scope response metadata to the same HTTP attempt as time_points."""
        extra = output.extra_perf_data
        extra["attempt"] = extra.get("attempt", 0) + 1
        for field in ("server_request_id", "id_status", "cached_tokens", "usage_prompt_tokens"):
            extra.pop(field, None)
        return await super().stream_infer(request_body, output)

    async def _parse_usage(self, json_content, output):
        # Chat and raw-ID completions both visit this hook on every SSE,
        # including the role-only event and the final usage event.
        extra = output.extra_perf_data
        rid = json_content.get("id")
        if isinstance(rid, str) and rid and extra.get("id_status") != "id_conflict":
            if extra.setdefault("server_request_id", rid) != rid:
                extra.update(server_request_id=None, id_status="id_conflict")
        await super()._parse_usage(json_content, output)

    async def generate(self, input_data, max_out_len, output, **kwargs):
        if self.turn_interval > 0 and output.turn_id > 0:
            await asyncio.sleep(self.turn_interval)
        return await super().generate(input_data, max_out_len, output, **kwargs)


class CacheUsageChat(TurnIntervalChat):
    async def _parse_usage(self, json_content, output):
        await super()._parse_usage(json_content, output)
        usage = json_content.get("usage")
        if not isinstance(usage, dict):
            return
        # Keep both counters from the same (last) usage event. AISBench can
        # estimate input_tokens locally when the service omits prompt_tokens.
        details = usage.get("prompt_tokens_details")
        cached = details.get("cached_tokens") if isinstance(details, dict) else None
        output.extra_perf_data["cached_tokens"] = cached
        output.extra_perf_data["usage_prompt_tokens"] = usage.get("prompt_tokens")


class StrictTokenChat(CacheUsageChat):
    """Fit live conversations and compare server IDs, isolated per AISBench task."""

    replay_ids = False

    def __init__(self, *, strict_lengths, **kwargs):
        super().__init__(**kwargs)
        self.first, self.followup = strict_lengths
        self.tokenizer = AutoTokenizer.from_pretrained(self.path)

    async def get_request_body(self, input, max_out_len, output, **kwargs):
        body = dict(await super().get_request_body(input, max_out_len, output, **kwargs))
        # MMEngine's dict subclasses expose arbitrary attributes, which makes
        # Transformers mistake a single chat for a batch of conversations.
        messages = [dict(message) for message in body["messages"]]
        previous_ids = None
        if output.turn_id:
            # The native inferencer replays the dataset's original questions.
            # Keep the adjusted questions sent on the wire and append its new reply/question.
            uid, turn, previous_messages, previous_ids = _history.get()
            if uid != output.uuid or turn + 1 != output.turn_id:
                raise RuntimeError("Strict token check lost the preceding conversation turn")
            if not self.replay_ids:
                messages[:-2] = previous_messages
        body["return_token_ids"] = True
        if self.replay_ids:
            template_kwargs = body.pop("chat_template_kwargs", {})
            if previous_ids is None:
                ids = await asyncio.to_thread(fit_prompt, self.tokenizer, messages, self.first, template_kwargs)
            else:
                if not previous_ids:
                    raise RuntimeError("上一轮未返回有效 token IDs，不能继续原始 ID 回填")
                suffix = await asyncio.to_thread(fit_token_suffix, self.tokenizer, messages[-1],
                                                 self.followup, template_kwargs, previous_ids[-1])
                ids = previous_ids + suffix
            del body["messages"]
            output.input = body["prompt"] = ids
            body["add_special_tokens"] = False
            return body
        output.input = body["messages"] = messages
        target = prompt_target(output.turn_id, self.first, self.followup, max_out_len)
        await asyncio.to_thread(fit_prompt, self.tokenizer, messages, target,
                                body.get("chat_template_kwargs", {}))
        return body

    async def _parse_usage(self, json_content, output):
        output.token_trace.observe(json_content)
        await super()._parse_usage(json_content, output)

    async def generate(self, input_data, max_out_len, output, **kwargs):
        previous = _history.get()[3] if output.turn_id else None
        trace = output.token_trace = TokenTrace()
        try:
            result = await super().generate(input_data, max_out_len, output, **kwargs)
        finally:
            del output.token_trace
        target = prompt_target(output.turn_id, self.first, self.followup, max_out_len)
        check = trace.check(target, max_out_len, previous)
        output.extra_perf_data["strict_tokens"] = check
        if self.replay_ids:
            if trace.prompt != output.input:
                check["errors"].append("server prompt_token_ids differ from the submitted prompt IDs")
            if check["errors"] or not output.success:
                output.success = False
                output.error_info = (f"Token ID replay failed at turn {output.turn_id + 1}: "
                                     f"{check['errors']} {output.error_info}. "
                                     "Check /v1/completions and return_token_ids.")
                return result
            if previous is not None:
                # Strict replay requires the same completion length on every turn.
                check["previous_prompt_tokens"] = len(previous) - max_out_len
        history_ids = trace.prompt + trace.generated if trace.prompt and trace.generated else []
        _history.set((output.uuid, output.turn_id, None if self.replay_ids else output.input, history_ids))
        return result


class TokenIDChat(StrictTokenChat):
    """Use AISBench's chat scheduler with vLLM's integer-prompt completions API."""

    replay_ids = True

    def _get_url(self):
        return urljoin(self.base_url, "v1/completions")

    async def parse_stream_response(self, data, output):
        for choice in data.get("choices", []):
            output.content += choice.get("text") or ""
        await self._parse_usage(data, output)

    parse_text_response = parse_stream_response
