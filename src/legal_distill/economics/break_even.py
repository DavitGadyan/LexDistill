"""Teacher-vs-student economics (build.md §12).

break_even_requests = one_time_cost / (teacher_cost_per_request - student_variable_cost_per_request)
computed only when the denominator is positive.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

from .pricing import cost_usd


@dataclass
class StudentCosts:
    avg_power_kw: float | None  # measured; None => unknown
    electricity_usd_per_kwh: float | None  # user-supplied; None => unknown
    seconds_per_request: float

    def variable_cost_per_request(self) -> float | None:
        if self.avg_power_kw is None or self.electricity_usd_per_kwh is None:
            return None
        return self.avg_power_kw * (self.seconds_per_request / 3600) * self.electricity_usd_per_kwh


def teacher_cost_per_request(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    return cost_usd(model, prompt_tokens, completion_tokens)


def hybrid_cost_per_request(teacher_cost: float, student_cost: float, fallback_fraction: float) -> float:
    """Student handles routine traffic; `fallback_fraction` escalates to the teacher."""
    return (1 - fallback_fraction) * student_cost + fallback_fraction * (teacher_cost + student_cost)


def break_even_requests(one_time_cost: float, teacher_cost: float, student_cost: float) -> float | None:
    denom = teacher_cost - student_cost
    if denom <= 0:
        return None
    return one_time_cost / denom


def sensitivity_grid(
    one_time_cost: float,
    models: list[str],
    prompt_tokens: list[int],
    completion_tokens: list[int],
    student_cost: float,
    fallback_fractions: list[float],
) -> list[dict]:
    rows = []
    for m, pt, ct, fb in product(models, prompt_tokens, completion_tokens, fallback_fractions):
        t = teacher_cost_per_request(m, pt, ct)
        h = hybrid_cost_per_request(t, student_cost, fb)
        rows.append(
            {
                "teacher_model": m,
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "fallback_fraction": fb,
                "teacher_cost_per_request": t,
                "hybrid_cost_per_request": h,
                "teacher_cost_per_1k": t * 1000,
                "hybrid_cost_per_1k": h * 1000,
                "break_even_requests": break_even_requests(one_time_cost, t, h),
            }
        )
    return rows
