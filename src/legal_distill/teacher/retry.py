"""Exponential backoff with full jitter + a simple async rate limiter."""

from __future__ import annotations

import asyncio
import random
import time
from typing import Awaitable, Callable, TypeVar

import anthropic

T = TypeVar("T")

# Retryable: rate limits, overload (529), 5xx, timeouts, connection errors.
RETRYABLE = (
    anthropic.RateLimitError,
    anthropic.InternalServerError,
    anthropic.APITimeoutError,
    anthropic.APIConnectionError,
)


def backoff_delay(attempt: int, base: float, cap: float, retry_after: float | None = None) -> float:
    if retry_after is not None:
        return min(cap, retry_after) + random.uniform(0, 1)
    return random.uniform(0, min(cap, base * (2 ** attempt)))


def _retry_after(exc: Exception) -> float | None:
    resp = getattr(exc, "response", None)
    if resp is None:
        return None
    try:
        return float(resp.headers.get("retry-after"))
    except (TypeError, ValueError):
        return None


async def with_retries(
    fn: Callable[[], Awaitable[T]], max_retries: int, base: float, cap: float, on_retry=None
) -> T:
    attempt = 0
    while True:
        try:
            return await fn()
        except RETRYABLE as e:
            status = getattr(e, "status_code", None)
            if attempt >= max_retries:
                raise
            delay = backoff_delay(attempt, base, cap, _retry_after(e))
            if on_retry:
                on_retry(attempt, delay, e, status)
            await asyncio.sleep(delay)
            attempt += 1


class RateLimiter:
    """At most `rpm` request starts per rolling minute."""

    def __init__(self, rpm: int):
        self.interval = 60.0 / max(1, rpm)
        self._next = 0.0
        self._lock = asyncio.Lock()

    async def wait(self) -> None:
        async with self._lock:
            now = time.monotonic()
            if now < self._next:
                await asyncio.sleep(self._next - now)
            self._next = max(now, self._next) + self.interval
