"""Accuracy / precision / recall / macro-F1 / confusion matrix (no sklearn dependency at call sites)."""

from __future__ import annotations

from collections import Counter


def confusion(y_true: list[str], y_pred: list[str], labels: list[str] | None = None) -> dict:
    labels = labels or sorted(set(y_true) | set(y_pred))
    m = {t: {p: 0 for p in labels} for t in labels}
    for t, p in zip(y_true, y_pred):
        if t in m and p in m[t]:
            m[t][p] += 1
    return {"labels": labels, "matrix": [[m[t][p] for p in labels] for t in labels]}


def per_class_prf(y_true: list[str], y_pred: list[str]) -> dict:
    labels = sorted(set(y_true) | set(y_pred))
    out = {}
    for c in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out[c] = {"precision": prec, "recall": rec, "f1": f1, "support": Counter(y_true)[c]}
    return out


def macro_f1(y_true: list[str], y_pred: list[str]) -> float | None:
    if not y_true:
        return None
    pc = per_class_prf(y_true, y_pred)
    present = [c for c in pc if pc[c]["support"] > 0]
    return sum(pc[c]["f1"] for c in present) / len(present) if present else None


def accuracy(y_true: list, y_pred: list) -> float | None:
    return None if not y_true else sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)
