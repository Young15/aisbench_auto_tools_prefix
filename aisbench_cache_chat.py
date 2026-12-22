"""AISBench chat adapter that keeps per-request usage in the performance details."""
from ais_bench.benchmark.models import VLLMCustomAPIChat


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
