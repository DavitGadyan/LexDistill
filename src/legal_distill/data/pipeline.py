"""validate -> dedupe -> accept/reject -> leakage-safe split."""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

from ..config import dataset_cfg, repo_path, teacher_cfg
from ..telemetry import get_logger, read_jsonl, run_metadata, write_jsonl
from .deduplicate import dedupe
from .pii import detect
from .schemas import TaskRecord
from .split import dataset_hash, leakage_report, split_rows
from .validators import accept, check_answer

log = get_logger("data.pipeline")


def validate(raw_path: str | Path | None = None, tasks_path: str | Path | None = None) -> dict:
    ds = dataset_cfg()
    p = ds["paths"]
    tasks = {r["task_id"]: r for r in read_jsonl(repo_path(tasks_path or p["tasks"]))}
    raw = read_jsonl(repo_path(raw_path or p["raw"]))
    threshold = ds["quality"]["accept_threshold"]
    accepted, rejected = [], []
    for row in raw:
        t = tasks.get(row["task_id"])
        if t is None:
            rejected.append({**row, "reasons": ["unknown_task_id"]})
            continue
        task = TaskRecord(**t)
        rep = check_answer(task, row.get("answer"))
        pii = detect(task.scenario + " " + task.question)
        ok, reasons, score = (False, rep.critical or ["schema_invalid"], 0.0)
        if rep.schema_valid:
            ok, reasons, score = accept(task, rep.corrected, rep, row.get("critique"), threshold)
        if pii:
            ok, reasons = False, reasons + ["pii_detected"]
        rec = {"task": t, "answer": rep.corrected if rep.schema_valid else row.get("answer"), "model": row["model"],
               "quality": score, "checks": rep.to_dict(), "critique": row.get("critique"),
               "prompt_version": row.get("prompt_version"), "cost_usd": row.get("cost_usd")}
        (accepted if ok else rejected).append(rec if ok else {**rec, "reasons": reasons})
    kept, dups = dedupe(accepted, key=lambda r: r["task"]["question"] + " " + r["task"].get("scenario", ""),
                        id_of=lambda r: r["task"]["task_id"],
                        near_ok=lambda r: r["task"].get("origin") != "deterministic")
    rejected += [{**d, "reasons": [f"duplicate_{d['dup_kind']}_of:{d['dup_of']}"]} for d in dups]
    write_jsonl(repo_path(p["accepted"]), kept)
    write_jsonl(repo_path(p["rejected"]), rejected)

    reasons = Counter(r for rj in rejected for r in rj.get("reasons", []))
    by_task = Counter(r["task"]["task_type"] for r in kept)
    # human-review sample: all high-severity issue items + a random fraction of the rest
    rng = random.Random(0)
    frac = ds["quality"]["human_review_fraction"]
    review = [r for r in kept if any(i.get("severity") == "high" for i in r["answer"]["result"].get("issues", []))]
    review += [r for r in kept if r not in review and rng.random() < frac]
    write_jsonl(repo_path(p["accepted"]).parent / "human_review_sample.jsonl", review)
    summary = {
        "raw": len(raw), "accepted": len(kept), "rejected": len(rejected),
        "acceptance_rate": round(len(kept) / max(1, len(raw)), 3),
        "rejection_reasons": dict(reasons.most_common()), "accepted_by_task": dict(by_task),
        "human_review_sample": len(review),
    }
    log.info("validate: %s", json.dumps(summary, ensure_ascii=False))
    return summary


def prepare_data(freeze_eval: bool = False) -> dict:
    ds = dataset_cfg()
    p = ds["paths"]
    rows = read_jsonl(repo_path(p["accepted"]))
    gold_models = {teacher_cfg()["gold_model"]}
    if freeze_eval and repo_path(p["test"]).exists():
        splits = frozen_split(rows, p, gold_models)
    else:
        splits = split_rows(rows, ds["split"], ds["split"]["seed"], ds["split"]["ood_sources"], gold_models)
    excluded = splits.pop("_excluded_ood", 0)
    for name in ["train", "validation", "test", "gold", "ood"]:
        write_jsonl(repo_path(p[name]), splits[name])
    manifest = run_metadata({
        "dataset_hash": dataset_hash(rows),
        "counts": {k: len(v) for k, v in splits.items()},
        "by_task": {k: dict(Counter(r["task"]["task_type"] for r in v)) for k, v in splits.items()},
        "leakage": leakage_report(splits),
        "frozen_eval": freeze_eval, "excluded_new_ood_rows": excluded,
        "as_of_date": ds["as_of_date"],
    })
    (repo_path(p["accepted"]).parent / "split_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    log.info("prepare-data: %s", manifest["counts"])
    return manifest


def frozen_split(rows: list[dict], p: dict, gold_models: set[str]) -> dict:
    """Keep validation/test/OOD exactly as they are; every new row goes to train.

    New rows whose chunk group is already in validation/test are kept out of train (leakage). New rows
    from the OOD law are excluded entirely so the OOD set stays fixed and is never trained on.
    """
    from .split import group_key

    ds = dataset_cfg()
    ood_laws = set(ds["split"]["ood_sources"])
    out = {k: read_jsonl(repo_path(p[k])) for k in ("validation", "test", "ood")}
    held = {r["task"]["task_id"] for k in out for r in out[k]}
    held_groups = {group_key(r) for k in ("validation", "test") for r in out[k]}
    out["train"], excluded = [], 0
    for r in rows:
        if r["task"]["task_id"] in held:
            continue
        if r["task"]["source"]["law_id"] in ood_laws or group_key(r) in held_groups:
            excluded += 1
            continue
        out["train"].append(r)
    out["gold"] = [r for r in out["test"] if r.get("model") in gold_models or r["task"].get("origin") == "deterministic"]
    out["_excluded_ood"] = excluded
    return out
