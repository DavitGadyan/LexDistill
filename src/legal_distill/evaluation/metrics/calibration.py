"""Calibration: ECE, Brier score, reliability-diagram bins.

ECE   = sum_b |S_b|/N * |acc(S_b) - conf(S_b)|
Brier = 1/N * sum_i (p_i - y_i)^2
"""

from __future__ import annotations


def reliability_bins(conf: list[float], correct: list[bool], n_bins: int = 10) -> list[dict]:
    bins = [{"lo": i / n_bins, "hi": (i + 1) / n_bins, "n": 0, "sum_conf": 0.0, "sum_acc": 0.0} for i in range(n_bins)]
    for p, y in zip(conf, correct):
        p = min(max(float(p), 0.0), 1.0)
        b = bins[min(int(p * n_bins), n_bins - 1)]
        b["n"] += 1
        b["sum_conf"] += p
        b["sum_acc"] += float(y)
    out = []
    for b in bins:
        n = b["n"]
        out.append({"lo": b["lo"], "hi": b["hi"], "n": n,
                    "conf": b["sum_conf"] / n if n else None, "acc": b["sum_acc"] / n if n else None})
    return out


def ece(conf: list[float], correct: list[bool], n_bins: int = 10) -> float | None:
    N = len(conf)
    if N == 0:
        return None
    return sum(b["n"] / N * abs(b["acc"] - b["conf"]) for b in reliability_bins(conf, correct, n_bins) if b["n"])


def brier(conf: list[float], correct: list[bool]) -> float | None:
    if not conf:
        return None
    return sum((min(max(p, 0), 1) - float(y)) ** 2 for p, y in zip(conf, correct)) / len(conf)
