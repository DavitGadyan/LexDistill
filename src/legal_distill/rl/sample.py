"""Stage A/B candidates: k sampled answers per train prompt from an adapter, scored with the reward.

One generate() call per prompt with num_return_sequences=k (the prompt is encoded once).
Output is appended per prompt and resumed by task_id, so an interrupted run loses at most one prompt.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from ..config import dataset_cfg, repo_path
from ..data.schemas import TaskRecord
from ..serving.inference import extract_json
from ..telemetry import get_logger, read_jsonl
from .reward import reward, rl_cfg

log = get_logger("rl.sample")


def weighted_pick(rows: list[dict], n: int, task_weights: dict, seed: int) -> list[dict]:
    """n rows without replacement, P(row) proportional to its task-type weight (Efraimidis-Spirakis keys)."""
    rng = random.Random(seed)
    keyed = []
    for r in rows:
        w = float(task_weights.get(r["task"]["task_type"], 1.0))
        if w > 0:
            keyed.append((rng.random() ** (1.0 / w), r))
    keyed.sort(key=lambda x: -x[0])
    return [r for _, r in keyed[:n]]


def candidate_prompts(cfg: dict) -> list[dict]:
    rows = read_jsonl(repo_path(dataset_cfg()["paths"]["train"]))
    excl = {r["task"]["task_id"] for r in read_jsonl(repo_path(cfg["exclude_file"]))} if cfg.get("exclude_file") else set()
    pool = [r for r in rows if r["task"]["task_id"] not in excl and r.get("answer")]
    return weighted_pick(pool, cfg["max_prompts"], cfg.get("task_weights") or {}, cfg.get("seed", 7))


def sample(adapter: str, out_path: str | Path, max_prompts: int | None = None) -> Path:
    import torch

    from .policy import load_policy, prompt_ids

    cfg = dict(rl_cfg()["sample"])
    if max_prompts:
        cfg["max_prompts"] = max_prompts
    out_path = Path(repo_path(out_path))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {r["task_id"] for r in read_jsonl(out_path)} if out_path.exists() else set()
    todo = [r for r in candidate_prompts(cfg) if r["task"]["task_id"] not in done]
    log.info("sampling k=%d for %d prompts (%d already done) from %s", cfg["k"], len(todo), len(done), adapter)
    if not todo:
        return out_path
    tok, model, _ = load_policy(adapter, trainable=False)
    model.eval()
    with open(out_path, "a", encoding="utf-8") as f:
        for i, row in enumerate(todo):
            task = TaskRecord(**row["task"])
            p = prompt_ids(tok, task)
            enc = torch.tensor([p], device=model.device)
            with torch.no_grad():
                gen = model.generate(input_ids=enc, attention_mask=torch.ones_like(enc), do_sample=True,
                                     temperature=cfg["temperature"], top_p=cfg["top_p"],
                                     num_return_sequences=cfg["k"], max_new_tokens=cfg["max_new_tokens"],
                                     pad_token_id=tok.pad_token_id)
            cands = []
            for seq in gen[:, len(p):]:
                text = tok.decode(seq, skip_special_tokens=True)
                ans, err = extract_json(text)
                r, sc = reward(task, ans, row["answer"])
                cands.append({"text": text, "answer": ans, "parse_error": err, "reward": r,
                              "success": bool(sc.get("success")), "critical": bool(sc.get("critical")),
                              "schema_valid": bool(sc.get("schema_valid")), "primary": sc.get("primary")})
            f.write(json.dumps({"task_id": task.task_id, "task_type": row["task"]["task_type"], "adapter": adapter,
                                "candidates": cands}, ensure_ascii=False) + "\n")
            f.flush()
            if (i + 1) % 10 == 0:
                rs = [c["reward"] for c in cands]
                log.info("%d/%d  last prompt rewards %s", i + 1, len(todo), [round(x, 2) for x in rs])
    del model
    torch.cuda.empty_cache()
    return out_path
