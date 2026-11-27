"""Exact + near-duplicate detection with MinHash LSH over question+scenario."""

from __future__ import annotations

import hashlib
import re

from datasketch import MinHash, MinHashLSH


def _shingles(text: str, k: int = 5) -> set[str]:
    t = re.sub(r"\W+", " ", text.lower()).strip()
    return {t[i: i + k] for i in range(max(1, len(t) - k + 1))}


def minhash(text: str, num_perm: int = 128) -> MinHash:
    m = MinHash(num_perm=num_perm)
    for s in _shingles(text):
        m.update(s.encode("utf-8"))
    return m


def dedupe(rows: list[dict], key=lambda r: r["question"] + " " + r.get("scenario", ""), threshold: float = 0.85,
           id_of=lambda r: r["task_id"], near_ok=lambda r: True):
    """Return (kept, dropped) — dropped rows get `dup_of`.

    `near_ok(r)` False disables near-duplicate matching for a row (exact dups are
    still removed): templated numeric tasks share wording but differ in numbers."""
    lsh = MinHashLSH(threshold=threshold, num_perm=128)
    seen_exact: dict[str, str] = {}
    kept, dropped = [], []
    for r in rows:
        text = key(r)
        h = hashlib.sha1(text.strip().lower().encode()).hexdigest()
        rid = id_of(r)
        if h in seen_exact:
            dropped.append({**r, "dup_of": seen_exact[h], "dup_kind": "exact"})
            continue
        seen_exact[h] = rid
        if not near_ok(r):
            kept.append(r)
            continue
        m = minhash(text)
        near = lsh.query(m)
        if near:
            dropped.append({**r, "dup_of": near[0], "dup_kind": "near"})
            continue
        lsh.insert(rid, m)
        kept.append(r)
    return kept, dropped
