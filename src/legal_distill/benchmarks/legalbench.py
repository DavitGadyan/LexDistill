"""Small LegalBench subset (general legal reasoning; US-law, English).

Zero-shot, answer-only prompts; exact match after normalisation. Used as a
"general legal reasoning not lost" check alongside the ES-ImmTax headline.
Dataset: https://huggingface.co/datasets/nguha/legalbench (per-task licences;
see the dataset card). Items are downloaded on the GPU machine at run time.
"""

from __future__ import annotations

import json
import re

from ..config import load_yaml, repo_path
from ..telemetry import get_logger

log = get_logger("bench.legalbench")


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def load_items(task: str, limit: int) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("nguha/legalbench", task, split="test")
    items = []
    for row in ds.select(range(min(limit, len(ds)))):
        q = row.get("text") or row.get("question") or json.dumps({k: v for k, v in row.items() if k not in ("answer", "index")})
        items.append({"task": task, "input": q, "answer": str(row["answer"]), "index": row.get("index")})
    return items


def prompt_for(item: dict, labels: list[str]) -> str:
    opts = f" Answer with exactly one of: {', '.join(labels)}." if labels and len(labels) <= 12 else ""
    return f"{item['input']}\n\nAnswer concisely.{opts}\nAnswer:"


def run_local(backend, label: str) -> dict:
    cfg = load_yaml("benchmarks.yaml")["benchmarks"]["legalbench"]
    results = {}
    for task in cfg["tasks"]:
        try:
            items = load_items(task, cfg["max_items_per_task"])
        except Exception as e:
            log.warning("legalbench task %s unavailable: %s", task, e)
            continue
        labels = sorted({i["answer"] for i in items})
        correct = 0
        for it in items:
            g = backend.generate_messages([{"role": "user", "content": prompt_for(it, labels)}])
            pred = _norm(g.text.split("\n")[0])
            correct += int(pred == _norm(it["answer"]) or pred.startswith(_norm(it["answer"])))
        results[task] = {"n": len(items), "accuracy": correct / len(items) if items else None}
    out = {"label": label, "results": results,
           "mean_accuracy": sum(r["accuracy"] for r in results.values() if r["accuracy"] is not None) / max(1, len(results))}
    p = repo_path("reports/legalbench")
    p.mkdir(parents=True, exist_ok=True)
    (p / f"{label}.json").write_text(json.dumps(out, indent=2))
    return out
