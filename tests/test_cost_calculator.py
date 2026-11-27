import pytest

from legal_distill.economics.break_even import (StudentCosts, break_even_requests, hybrid_cost_per_request,
                                                sensitivity_grid, teacher_cost_per_request)
from legal_distill.economics.pricing import cost_usd, estimate_generation


def test_build_md_examples():
    # build.md §12: 2,000 in + 1,000 out per example
    assert cost_usd("claude-opus-5-5", 2_000_000, 1_000_000) == pytest.approx(28.0)
    assert cost_usd("claude-sonnet-5-5", 2_000_000, 1_000_000) == pytest.approx(14.0)
    assert teacher_cost_per_request("claude-opus-5-5", 2000, 1000) == pytest.approx(0.028)


def test_unknown_model_raises():
    with pytest.raises(KeyError):
        cost_usd("claude-imaginary-9", 1, 1)


def test_estimate_contingency():
    e = estimate_generation("claude-sonnet-5-5", 1000, 2000, 1000, effort="none", contingency=0.2)
    assert e.cost_usd == pytest.approx(14.0)
    assert e.cost_with_contingency_usd == pytest.approx(16.8)


def test_break_even():
    assert break_even_requests(154.0, 0.028, 0.0) == pytest.approx(5500)
    assert break_even_requests(100.0, 0.01, 0.02) is None  # denominator <= 0


def test_hybrid_and_student_costs():
    assert hybrid_cost_per_request(0.028, 0.001, 0.1) == pytest.approx(0.9 * 0.001 + 0.1 * 0.029)
    assert StudentCosts(None, 0.2, 5).variable_cost_per_request() is None
    assert StudentCosts(0.3, 0.2, 3600).variable_cost_per_request() == pytest.approx(0.06)


def test_grid_shape():
    g = sensitivity_grid(150, ["claude-opus-5-5", "claude-sonnet-5-5"], [1000, 4000], [500], 0.0005, [0.0, 0.2])
    assert len(g) == 8 and all(r["break_even_requests"] for r in g)
