"""Text-similarity helpers (secondary metrics only; never primary legal correctness)."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter


def _toks(s: str) -> list[str]:
    s = unicodedata.normalize("NFKD", s.lower())
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return re.findall(r"\w+", s)


def token_f1(pred: str, ref: str) -> float:
    p, r = _toks(pred), _toks(ref)
    if not p or not r:
        return float(p == r)
    common = Counter(p) & Counter(r)
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec, rec = same / len(p), same / len(r)
    return 2 * prec * rec / (prec + rec)


def rouge_l(pred: str, ref: str) -> float:
    a, b = _toks(pred), _toks(ref)
    if not a or not b:
        return 0.0
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a)):
        for j in range(len(b)):
            dp[i + 1][j + 1] = dp[i][j] + 1 if a[i] == b[j] else max(dp[i][j + 1], dp[i + 1][j])
    lcs = dp[-1][-1]
    p, r = lcs / len(a), lcs / len(b)
    return 0.0 if lcs == 0 else 2 * p * r / (p + r)


def set_match_prf(pred: list[str], ref: list[str], threshold: float = 0.5) -> dict:
    """Greedy one-to-one matching by token F1 >= threshold -> precision/recall/F1."""
    used = set()
    tp = 0
    for p in pred:
        best, bj = 0.0, None
        for j, r in enumerate(ref):
            if j in used:
                continue
            s = token_f1(p, r)
            if s > best:
                best, bj = s, j
        if bj is not None and best >= threshold:
            used.add(bj)
            tp += 1
    prec = tp / len(pred) if pred else (1.0 if not ref else 0.0)
    rec = tp / len(ref) if ref else 1.0
    f1 = 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)
    return {"precision": prec, "recall": rec, "f1": f1}


def span_iou(a: tuple[int, int], b: tuple[int, int]) -> float:
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0
