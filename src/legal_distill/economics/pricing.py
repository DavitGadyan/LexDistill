"""Token pricing and cost estimation (build.md §12).

teacher_cost_usd = input_tokens/1e6 * input_rate + output_tokens/1e6 * output_rate
Thinking tokens are billed as output tokens and are included in usage.output_tokens.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..config import budget_cfg


@dataclass(frozen=True)
class Price:
    input: float  # USD per 1M input tokens
    output: float  # USD per 1M output tokens
    cache_read: float | None = None


def price_table() -> dict[str, Price]:
    raw = budget_cfg()["pricing_snapshot"]["usd_per_million_tokens"]
    return {m: Price(**v) for m, v in raw.items()}


def get_price(model: str, table: dict[str, Price] | None = None) -> Price:
    table = table or price_table()
    if model not in table:
        raise KeyError(
            f"No pricing for model '{model}'. Add it to configs/cost_budget.yaml "
            "after checking https://claude.com/pricing."
        )
    return table[model]


def cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
    table: dict[str, Price] | None = None,
) -> float:
    p = get_price(model, table)
    cost = input_tokens / 1e6 * p.input + output_tokens / 1e6 * p.output
    if cache_read_tokens:
        cost += cache_read_tokens / 1e6 * (p.cache_read if p.cache_read is not None else p.input)
    return cost


def cost_from_usage(model: str, usage: Any) -> float:
    """usage: anthropic Usage object or dict with input_tokens/output_tokens."""
    get = (lambda k: getattr(usage, k, 0) or 0) if not isinstance(usage, dict) else (lambda k: usage.get(k, 0) or 0)
    cache_write = get("cache_creation_input_tokens")
    # cache writes billed at ~1.25x input (5-min TTL)
    p = get_price(model)
    return (
        cost_usd(model, get("input_tokens"), get("output_tokens"), get("cache_read_input_tokens"))
        + cache_write / 1e6 * p.input * 1.25
    )


@dataclass
class Estimate:
    model: str
    examples: int
    input_tokens: int
    output_tokens: int
    cost_usd: float
    cost_with_contingency_usd: float


def estimate_generation(
    model: str,
    examples: int,
    avg_input_tokens: int | None = None,
    avg_output_tokens: int | None = None,
    effort: str = "medium",
    contingency: float | None = None,
) -> Estimate:
    cfg = budget_cfg()
    est = cfg["estimation"]
    ain = avg_input_tokens or est["avg_input_tokens"]
    aout = avg_output_tokens or est["avg_output_tokens"]
    mult = est.get("thinking_output_multiplier", {}).get(effort, 1.0)
    cont = cfg["budget"]["contingency"] if contingency is None else contingency
    tin = int(examples * ain)
    tout = int(examples * aout * mult)
    c = cost_usd(model, tin, tout)
    return Estimate(model, examples, tin, tout, round(c, 4), round(c * (1 + cont), 4))


def cost_per_success(total_cost: float, successes: int) -> float | None:
    return None if successes <= 0 else total_cost / successes
