"""Latency / throughput summaries.

TPOT = (T_total - TTFT) / (N_output - 1); throughput = output tokens / generation time.
"""

from __future__ import annotations

import numpy as np


def pct(xs: list[float], q: float) -> float | None:
    xs = [x for x in xs if x is not None]
    return float(np.percentile(xs, q)) if xs else None


def summarize(records: list[dict]) -> dict:
    lat = [r.get("latency_s") for r in records]
    ttft = [r.get("ttft_s") for r in records]
    tpot = []
    tps = []
    for r in records:
        n, t, f = r.get("output_tokens"), r.get("latency_s"), r.get("ttft_s")
        if n and n > 1 and t is not None and f is not None and t > f:
            tpot.append((t - f) / (n - 1))
        if n and t:
            tps.append(n / t)
    return {
        "latency_p50_s": pct(lat, 50), "latency_p95_s": pct(lat, 95),
        "ttft_p50_s": pct(ttft, 50), "ttft_p95_s": pct(ttft, 95),
        "tpot_p50_ms": (pct(tpot, 50) or 0) * 1000 if tpot else None,
        "tokens_per_s_p50": pct(tps, 50),
        "output_tokens_mean": float(np.mean([r["output_tokens"] for r in records if r.get("output_tokens")]))
        if any(r.get("output_tokens") for r in records) else None,
        "latency_cdf": sorted(x for x in lat if x is not None),
    }
