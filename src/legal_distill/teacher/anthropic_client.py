"""Thin async wrapper over the Anthropic Messages API for structured outputs.

- Uses `client.messages.parse(output_format=<pydantic model>)` so the response
  is constrained to, and validated against, the task schema.
- `output_config.effort` controls thinking depth on Claude 5.x models (thinking
  cannot be disabled on Opus 5.5; it is billed as output tokens).
- Records usage, latency, stop_reason and cost for every call.
- Refusals (`stop_reason == "refusal"`) are retried once on the configured
  fallback model, client-side, and recorded as such.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import anthropic
from pydantic import BaseModel

from ..config import local_only
from ..economics.pricing import cost_from_usage
from ..telemetry import get_logger
from .retry import RateLimiter, with_retries

log = get_logger("teacher.client")


@dataclass
class CallResult:
    model: str
    parsed: dict | None
    raw_text: str
    stop_reason: str | None
    usage: dict
    cost_usd: float
    latency_s: float
    ttft_s: float | None = None
    error: str | None = None
    fallback_used: bool = False
    extra: dict = field(default_factory=dict)


def _usage_dict(u: Any) -> dict:
    keys = ["input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"]
    return {k: int(getattr(u, k, 0) or 0) for k in keys}


class ClaudeClient:
    def __init__(self, max_retries: int = 6, backoff_base: float = 2.0, backoff_cap: float = 60.0,
                 rpm: int = 40, fallback_model: str | None = None):
        if local_only():
            raise RuntimeError("LOCAL_ONLY=1: external Claude calls are disabled.")
        # SDK retries off; we own retry policy (jitter + retry-after + logging).
        self.client = anthropic.AsyncAnthropic(max_retries=0, timeout=600.0)
        self.max_retries, self.base, self.cap = max_retries, backoff_base, backoff_cap
        self.limiter = RateLimiter(rpm)
        self.fallback_model = fallback_model

    async def structured(
        self,
        model: str,
        system: str,
        user: str,
        schema: type[BaseModel],
        effort: str = "medium",
        max_tokens: int = 16000,
        _is_fallback: bool = False,
    ) -> CallResult:
        await self.limiter.wait()
        t0 = time.perf_counter()

        async def call():
            return await self.client.messages.parse(
                model=model,
                max_tokens=max_tokens,
                system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                messages=[{"role": "user", "content": user}],
                output_format=schema,
                output_config={"effort": effort},
            )

        def on_retry(attempt, delay, e, status):
            log.warning("retry %d in %.1fs (%s %s)", attempt + 1, delay, type(e).__name__, status)

        try:
            resp = await with_retries(call, self.max_retries, self.base, self.cap, on_retry)
        except anthropic.BadRequestError as e:
            return CallResult(model, None, "", None, {}, 0.0, time.perf_counter() - t0, error=f"bad_request: {e.message}")
        except anthropic.APIStatusError as e:
            return CallResult(model, None, "", None, {}, 0.0, time.perf_counter() - t0, error=f"api_{e.status_code}: {e.message}")
        except anthropic.APIConnectionError as e:
            return CallResult(model, None, "", None, {}, 0.0, time.perf_counter() - t0, error=f"connection: {e}")
        latency = time.perf_counter() - t0
        usage = _usage_dict(resp.usage)
        cost = cost_from_usage(model, usage)
        text = "".join(b.text for b in resp.content if b.type == "text")

        if resp.stop_reason == "refusal":
            log.warning("refusal from %s", model)
            if self.fallback_model and not _is_fallback and self.fallback_model != model:
                fb = await self.structured(self.fallback_model, system, user, schema, effort, max_tokens, True)
                fb.cost_usd += cost
                fb.fallback_used = True
                return fb
            return CallResult(model, None, text, resp.stop_reason, usage, cost, latency, error="refusal")
        if resp.stop_reason == "max_tokens":
            return CallResult(model, None, text, resp.stop_reason, usage, cost, latency, error="max_tokens")

        parsed = resp.parsed_output.model_dump(mode="json") if resp.parsed_output is not None else None
        return CallResult(model, parsed, text, resp.stop_reason, usage, cost, latency,
                          error=None if parsed is not None else "parse_failed")

    async def aclose(self) -> None:
        await self.client.close()
