"""AISBench chat adapter that keeps per-request usage in the performance details."""
import asyncio
from contextvars import ContextVar

from ais_bench.benchmark.models import VLLMCustomAPIChat
from transformers import AutoTokenizer

from strict_tokens import TokenTrace, fit_prompt, prompt_target


# MultiTurnGenInferencer runs all turns of one conversation in one async task.
_history = ContextVar("strict_chat_history")


class CacheUsageChat(VLLMCustomAPIChat):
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

    def __init__(self, *, strict_lengths, **kwargs):
        super().__init__(**kwargs)
        self.first, self.followup = strict_lengths
        self.tokenizer = AutoTokenizer.from_pretrained(self.path)

    async def get_request_body(self, input, max_out_len, output, **kwargs):
        body = dict(await super().get_request_body(input, max_out_len, output, **kwargs))
        # MMEngine's dict subclasses expose arbitrary attributes, which makes
        # Transformers mistake a single chat for a batch of conversations.
        messages = [dict(message) for message in body["messages"]]
        output.input = body["messages"] = messages
        if output.turn_id:
            # The native inferencer replays the dataset's original questions.
            # Keep the adjusted questions sent on the wire and append its new reply/question.
            uid, turn, previous_messages, _ = _history.get()
            if uid != output.uuid or turn + 1 != output.turn_id:
                raise RuntimeError("Strict token check lost the preceding conversation turn")
            messages[:-2] = previous_messages
        target = prompt_target(output.turn_id, self.first, self.followup, max_out_len)
        await asyncio.to_thread(fit_prompt, self.tokenizer, messages, target,
                                body.get("chat_template_kwargs", {}))
        body["return_token_ids"] = True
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
        output.extra_perf_data["strict_tokens"] = trace.check(target, max_out_len, previous)
        history_ids = trace.prompt + trace.generated if trace.prompt and trace.generated else []
        _history.set((output.uuid, output.turn_id, output.input, history_ids))
        return result
