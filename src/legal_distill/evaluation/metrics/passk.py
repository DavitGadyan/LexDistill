"""pass@k and pass^k from n samples with c correct (unbiased estimators).

pass@k = 1 - C(n-c, k) / C(n, k)   P(at least one of k draws is correct)   [Chen et al. 2021]
pass^k = C(c, k) / C(n, k)         P(all k draws are correct)               [tau-bench consistency]
With per-attempt success p and independent attempts these reduce to
1-(1-p)^k and p^k respectively.
"""

from __future__ import annotations

from math import comb


def pass_at_k(n: int, c: int, k: int) -> float:
    if k > n:
        raise ValueError("k must be <= n")
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def pass_hat_k(n: int, c: int, k: int) -> float:
    if k > n:
        raise ValueError("k must be <= n")
    return comb(c, k) / comb(n, k)


def aggregate(results: list[tuple[int, int]], ks: list[int]) -> dict:
    """results: list of (n, c) per problem."""
    out = {}
    for k in ks:
        valid = [(n, c) for n, c in results if n >= k]
        if not valid:
            continue
        out[f"pass@{k}"] = sum(pass_at_k(n, c, k) for n, c in valid) / len(valid)
        out[f"pass^{k}"] = sum(pass_hat_k(n, c, k) for n, c in valid) / len(valid)
    return out
