"""Turn scored samples into Stage A rows (rejection-sampling fine-tuning) and Stage B DPO pairs."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from ..config import dataset_cfg, repo_path
from ..telemetry import get_logger, read_jsonl, write_jsonl
from ..training.format_dataset import target_text
from .reward import reward, rl_cfg

log = get_logger("rl.build")


def _train_by_id() -> dict[str, dict]:
    return {r["task"]["task_id"]: r for r in read_jsonl(repo_path(dataset_cfg()["paths"]["train"]))}


def build_rft(samples_path: str | Path, out: str | Path | None = None) -> dict:
    """E3 rows + one row per sampled prompt: best successful, non-critical self-sample, else the teacher answer."""
    cfg = rl_cfg()["rft"]
    base = read_jsonl(repo_path(cfg["base_rows"]))
    have = {r["task"]["task_id"] for r in base}
    train = _train_by_id()
    rows, src = list(base), Counter()
    for s in read_jsonl(repo_path(samples_path)):
        tid = s["task_id"]
        if tid in have or tid not in train:
            continue
        ok = [c for c in s["candidates"] if c["success"] and not c["critical"] and c["answer"]]
        t = train[tid]
        if ok:
            best = max(ok, key=lambda c: c["reward"])
            rows.append({"task": t["task"], "answer": best["answer"], "model": "self-rft", "quality": t.get("quality")})
            src["self"] += 1
        else:
            rows.append({k: t[k] for k in ("task", "answer", "model", "quality") if k in t})
            src["teacher"] += 1
        have.add(tid)
    out = Path(repo_path(out or cfg["out"]))
    write_jsonl(out, rows)
    info = {"rows": len(rows), "base_rows": len(base), "added_self": src["self"], "added_teacher": src["teacher"], "out": str(out)}
    log.info("RFT rows: %s", info)
    return info


def build_dpo_pairs(samples_path: str | Path, out: str | Path | None = None) -> dict:
    """Pairs (chosen, rejected) with reward(chosen) - reward(rejected) >= min_margin.

    Candidates per prompt = the k self-samples (+ the teacher/oracle answer). The best candidates are paired
    with the worst ones; a "chosen" answer must be schema-valid, non-critical and successful.
    """
    cfg = rl_cfg()["dpo"]
    train = _train_by_id()
    pairs, by_task = [], Counter()
    for s in read_jsonl(repo_path(samples_path)):
        t = train.get(s["task_id"])
        if not t:
            continue
        cands = [{"text": c["text"], "reward": c["reward"], "good": c["success"] and not c["critical"] and c["schema_valid"],
                  "src": "self"} for c in s["candidates"]]
        if cfg.get("include_teacher", True):
            r, sc = reward(t["task"], t["answer"], t["answer"])
            cands.append({"text": target_text(t["answer"]), "reward": r,
                          "good": bool(sc.get("success")) and not sc.get("critical"), "src": "teacher"})
        chosen = sorted([c for c in cands if c["good"]], key=lambda c: -c["reward"])
        rejected = sorted([c for c in cands if c["src"] == "self"], key=lambda c: c["reward"])
        n = 0
        for ch, rj in zip(chosen, rejected):
            if n >= cfg["max_pairs_per_prompt"]:
                break
            if ch["reward"] - rj["reward"] >= cfg["min_margin"] and ch["text"].strip() != rj["text"].strip():
                pairs.append({"task_id": s["task_id"], "task": t["task"], "chosen": ch["text"], "rejected": rj["text"],
                              "chosen_reward": ch["reward"], "rejected_reward": rj["reward"], "chosen_src": ch["src"]})
                by_task[s["task_type"]] += 1
                n += 1
    out = Path(repo_path(out or cfg["pairs_out"]))
    write_jsonl(out, pairs)
    info = {"pairs": len(pairs), "by_task": dict(by_task),
            "chosen_from_teacher": sum(p["chosen_src"] == "teacher" for p in pairs), "out": str(out)}
    log.info("DPO pairs: %s", json.dumps(info))
    return info
