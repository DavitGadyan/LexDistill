"""Leakage-safe splits (build.md §9).

Grouping unit:
  * LLM-question tasks: the source chunk (all questions about the same BOE
    chunk stay in one split, so the student never sees test articles' Q&A);
  * deterministic numeric/date tasks: each instance (numbers differ; the
    template is shared on purpose — we measure arithmetic, not memorisation).
Laws listed in dataset.split.ood_sources are held out entirely as OOD.
Gold = test-split items answered by the gold (Opus) teacher; never trained on.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict


def group_key(row: dict) -> str:
    t = row["task"]
    if t.get("origin") == "deterministic":
        return "det:" + t["task_id"]
    return "chunk:" + t["source"]["chunk_id"]


def split_rows(rows: list[dict], fractions: dict, seed: int, ood_sources: list[str], gold_models: set[str]):
    ood = [r for r in rows if r["task"]["source"]["law_id"] in set(ood_sources)]
    rest = [r for r in rows if r["task"]["source"]["law_id"] not in set(ood_sources)]
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rest:
        groups[group_key(r)].append(r)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    # stratify by task type of the group's first row so each split sees every task
    by_type: dict[str, list[str]] = defaultdict(list)
    for k in keys:
        by_type[groups[k][0]["task"]["task_type"]].append(k)
    out = {"train": [], "validation": [], "test": []}
    for _, ks in sorted(by_type.items()):
        n = len(ks)
        n_val = max(1, round(n * fractions["validation"])) if n >= 3 else 0
        n_test = max(1, round(n * fractions["test"])) if n >= 3 else 0
        # Gold-model groups fill the test slots first, so the gold split (test ∩ gold model) is not empty.
        g = [k for k in ks if any(r.get("model") in gold_models for r in groups[k])]
        o = [k for k in ks if k not in set(g)]
        ks = o[:n_val] + g[:n_test] + o[n_val:n_val + max(0, n_test - len(g))] + g[n_test:] + o[n_val + max(0, n_test - len(g)):]
        for i, k in enumerate(ks):
            dest = "validation" if i < n_val else "test" if i < n_val + n_test else "train"
            out[dest].extend(groups[k])
    out["ood"] = ood
    # Gold = test rows with an independent reference: a gold-model answer, or a deterministic task whose
    # numbers/dates are computed by code (verify/tax_calc, deadlines) rather than taken from the teacher.
    out["gold"] = [r for r in out["test"] if r.get("model") in gold_models or r["task"].get("origin") == "deterministic"]
    return out


def leakage_report(splits: dict) -> dict:
    def keys(name):
        return {group_key(r) for r in splits[name]}

    tr, va, te = keys("train"), keys("validation"), keys("test")
    return {"train_test_overlap": len(tr & te), "train_val_overlap": len(tr & va), "val_test_overlap": len(va & te),
            "ood_in_train": sum(1 for r in splits["train"] if r in splits["ood"])}


def dataset_hash(rows: list[dict]) -> str:
    h = hashlib.sha256()
    for r in sorted(rows, key=lambda r: r["task"]["task_id"]):
        h.update(json.dumps(r, sort_keys=True, ensure_ascii=False).encode())
    return h.hexdigest()[:16]
