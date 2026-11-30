"""Stage B: DPO on scorer-ranked (chosen, rejected) pairs, QLoRA on top of an existing adapter.

The reference policy is the initial adapter. At step 0 policy == reference, so the reference
log-probs are computed once with the same weights before any update (no second model in memory).
Loss = -log sigmoid(beta * [(log pi(c) - log ref(c)) - (log pi(r) - log ref(r))]), summed log-probs
over the answer tokens only (the prompt is context, as in SFT).
"""

from __future__ import annotations

import os
import random
from pathlib import Path

from ..config import repo_path
from ..rl.common import RunLog, optimizer, save_policy
from ..rl.reward import rl_cfg
from ..telemetry import get_logger, read_jsonl

log = get_logger("dpo")


def dpo_loss(pc, pr, rc, rr, beta: float):
    """Standard sigmoid DPO loss and diagnostics from summed log-probs (policy chosen/rejected, ref chosen/rejected)."""
    import torch.nn.functional as F

    margin = beta * ((pc - rc) - (pr - rr))
    return -F.logsigmoid(margin), margin


def encode_pairs(tok, pairs: list[dict], max_len: int) -> tuple[list[dict], int]:
    from ..rl.policy import completion_ids, prompt_ids

    out, dropped = [], 0
    for p in pairs:
        pi = prompt_ids(tok, p["task"])
        c, r = completion_ids(tok, p["chosen"]), completion_ids(tok, p["rejected"])
        if len(pi) + max(len(c), len(r)) > max_len:
            dropped += 1
            continue
        out.append({"p": pi, "c": c, "r": r, "task_id": p["task_id"]})
    return out, dropped


def train_dpo(init_adapter: str, pairs_path: str, experiment: str, output_dir: str) -> dict:
    import torch

    from ..rl.policy import load_policy, token_logps
    from ..training.gpu_utils import PowerSampler

    cfg = rl_cfg()["dpo"]
    pairs = read_jsonl(repo_path(pairs_path))
    if not pairs:
        raise RuntimeError(f"no DPO pairs in {pairs_path}")
    tok, model, base_meta = load_policy(init_adapter, trainable=True)
    data, dropped = encode_pairs(tok, pairs, cfg["max_seq_length"])
    rng = random.Random(cfg["seed"])
    rng.shuffle(data)
    n_val = max(1, int(len(data) * cfg["val_fraction"]))
    val, train = data[:n_val], data[n_val:]
    max_steps = int(os.getenv("LEXDISTILL_MAX_STEPS", "-1"))
    log.info("DPO: %d train / %d val pairs (%d dropped over max_len) from %s", len(train), len(val), dropped, init_adapter)

    # reference log-probs with the initial weights (policy == reference before the first update)
    model.eval()
    with torch.no_grad():
        for ex in train + val:
            ex["rc"] = float(token_logps(model, ex["p"], ex["c"]).sum())
            ex["rr"] = float(token_logps(model, ex["p"], ex["r"]).sum())

    def evaluate() -> dict:
        model.eval()
        acc, m = [], []
        with torch.no_grad():
            for ex in val:
                pc, pr = token_logps(model, ex["p"], ex["c"]).sum(), token_logps(model, ex["p"], ex["r"]).sum()
                _, margin = dpo_loss(pc, pr, ex["rc"], ex["rr"], cfg["beta"])
                acc.append(float(margin > 0))
                m.append(float(margin))
        model.train()
        return {"eval_pref_acc": sum(acc) / len(acc), "eval_margin": sum(m) / len(m)}

    ga = cfg["grad_accum"]
    total = (len(train) * cfg["epochs"]) // ga
    if max_steps > 0:
        total = min(total, max_steps)
    opt, sched, params = optimizer(model, cfg["learning_rate"], total, int(total * cfg["warmup_ratio"]))
    run = RunLog(experiment)
    run.log(step=0, **evaluate())
    model.train()
    step, acc_loss, acc_n, acc_win = 0, 0.0, 0, 0
    out_dir = Path(repo_path(output_dir))
    with PowerSampler() as power:
        for epoch in range(cfg["epochs"]):
            rng.shuffle(train)
            for i, ex in enumerate(train):
                pc = token_logps(model, ex["p"], ex["c"]).sum()
                pr = token_logps(model, ex["p"], ex["r"]).sum()
                loss, margin = dpo_loss(pc, pr, ex["rc"], ex["rr"], cfg["beta"])
                (loss / ga).backward()
                acc_loss += float(loss.detach())
                acc_win += int(float(margin) > 0)
                acc_n += 1
                if acc_n % ga == 0:
                    gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)
                    step += 1
                    rec = {"step": step, "epoch": epoch + i / len(train), "loss": acc_loss / ga,
                           "pref_acc": acc_win / ga, "learning_rate": sched.get_last_lr()[0], "grad_norm": float(gn)}
                    if step % 25 == 0 or step == total:
                        rec.update(evaluate())
                    run.log(**rec)
                    log.info("step %d/%d loss %.4f acc %.2f", step, total, rec["loss"], rec["pref_acc"])
                    acc_loss, acc_win = 0.0, 0
                    if step >= total:
                        break
            if step >= total:
                break
    final = evaluate()
    save_policy(model, tok, out_dir)
    return run.finish(out_dir, base_meta, {"stage": "dpo", "init_adapter": init_adapter, "train_examples": len(train),
                                           "val_pairs": len(val), "dropped_over_max_len": dropped, "steps": step,
                                           "eval_metrics": final, "power": power.summary(), "config": {"dpo": cfg}})
