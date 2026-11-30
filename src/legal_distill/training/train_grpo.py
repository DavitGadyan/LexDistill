"""Stage C: GRPO with verifiable rewards (RLVR), QLoRA, single 16 GB GPU.

Per step: for each of P train prompts sample G answers from the current policy, score them with
rl/reward.py, and use the group-normalised reward as the advantage. One gradient update per batch
of samples (on-policy), so the PPO ratio is 1 and only its gradient matters:
    loss = -mean_t[ exp(logp - logp.detach()) * A ] + beta * KL_k3(policy || ref)
The reference is a frozen copy of the initial adapter ("ref"), loaded as a second LoRA on the same
4-bit base, so the extra memory is one adapter, not one model. Groups whose rewards are all equal
carry no signal and are skipped (prompt filtering).
"""

from __future__ import annotations

import os
import random
from pathlib import Path

from ..config import dataset_cfg, repo_path
from ..data.schemas import TaskRecord
from ..rl.common import RunLog, optimizer, save_policy
from ..rl.reward import reward, rl_cfg
from ..telemetry import get_logger, read_jsonl

log = get_logger("grpo")

GROUPS = {"checked": {"tax_computation", "deadline_calendar", "status_transition"},
          "reference": {"eligibility_assessment", "statute_qa", "document_checklist"},
          "abstention": {"issue_spotting_abstention"}}


def group_advantages(rewards: list[float], eps: float = 1e-4) -> list[float] | None:
    """(r - mean) / std; None when the group has no reward spread."""
    n = len(rewards)
    m = sum(rewards) / n
    sd = (sum((r - m) ** 2 for r in rewards) / n) ** 0.5
    if sd < 1e-6:
        return None
    return [(r - m) / (sd + eps) for r in rewards]


def grpo_sample_loss(pol_lp, ref_lp, adv: float, beta: float):
    """Token-mean GRPO loss for one sample. pol_lp has grad; ref_lp is detached. Returns (loss, mean KL)."""
    import torch

    ratio = torch.exp(pol_lp - pol_lp.detach())       # == 1, gradient = d logp
    d = ref_lp - pol_lp
    kl = torch.exp(d) - d - 1                         # k3 estimator, >= 0
    return -(ratio * adv - beta * kl).mean(), kl.mean().detach()


def prompt_stream(cfg: dict, n: int) -> list[dict]:
    rows = [r for r in read_jsonl(repo_path(dataset_cfg()["paths"]["train"])) if r.get("answer")]
    rng = random.Random(cfg["seed"])
    pools = {g: [r for r in rows if r["task"]["task_type"] in tts] for g, tts in GROUPS.items()}
    for p in pools.values():
        rng.shuffle(p)
    mix = cfg["task_mix"]
    names = [g for g in GROUPS if pools[g] and mix.get(g, 0) > 0]
    out, idx = [], {g: 0 for g in names}
    for _ in range(n):
        g = rng.choices(names, weights=[mix[x] for x in names])[0]
        out.append(pools[g][idx[g] % len(pools[g])])
        idx[g] += 1
    return out


def train_grpo(init_adapter: str, experiment: str, output_dir: str) -> dict:
    import torch

    from ..rl.policy import POLICY, REF, completion_ids, load_policy, prompt_ids, token_logps, use_adapter
    from ..serving.inference import extract_json
    from ..training.gpu_utils import PowerSampler

    cfg = rl_cfg()["grpo"]
    steps = cfg["steps"]
    if int(os.getenv("LEXDISTILL_MAX_STEPS", "-1")) > 0:
        steps = min(steps, int(os.environ["LEXDISTILL_MAX_STEPS"]))
    G, P = cfg["group_size"], cfg["prompts_per_step"]
    tok, model, base_meta = load_policy(init_adapter, trainable=True, with_ref=True)
    opt, sched, params = optimizer(model, cfg["learning_rate"], steps, cfg["warmup_steps"])
    prompts = iter(prompt_stream(cfg, steps * P * 4))   # spare prompts replace filtered groups
    run = RunLog(experiment)
    out_dir = Path(repo_path(output_dir))
    seen = 0
    with PowerSampler() as power:
        for step in range(1, steps + 1):
            rewards_all, succ, kls, losses, used, skipped = [], [], [], [], 0, 0
            while used < P and skipped < 8 * P:
                row = next(prompts)
                task = TaskRecord(**row["task"])
                p = prompt_ids(tok, task)
                if len(p) > cfg["max_prompt_tokens"]:
                    continue
                seen += 1
                use_adapter(model, POLICY)
                model.eval()
                enc = torch.tensor([p], device=model.device)
                with torch.no_grad():
                    gen = model.generate(input_ids=enc, attention_mask=torch.ones_like(enc), do_sample=True,
                                         temperature=cfg["temperature"], top_p=cfg["top_p"], num_return_sequences=G,
                                         max_new_tokens=cfg["max_new_tokens"], pad_token_id=tok.pad_token_id,
                                         use_cache=True)
                texts = [tok.decode(s, skip_special_tokens=True) for s in gen[:, len(p):]]
                scored = [reward(task, extract_json(t)[0], row["answer"]) for t in texts]
                rs = [r for r, _ in scored]
                rewards_all += rs
                succ += [bool(sc.get("success")) for _, sc in scored]
                adv = group_advantages(rs)
                if adv is None:
                    skipped += 1
                    continue
                used += 1
                model.train()
                for text, a in zip(texts, adv):
                    c = completion_ids(tok, text)
                    use_adapter(model, REF)
                    with torch.no_grad():
                        ref_lp = token_logps(model, p, c)
                    use_adapter(model, POLICY)
                    pol_lp = token_logps(model, p, c)
                    loss, kl = grpo_sample_loss(pol_lp, ref_lp, a, cfg["beta_kl"])
                    (loss / (G * P)).backward()
                    losses.append(float(loss))
                    kls.append(float(kl))
            if not losses:  # every group this step had zero reward spread
                run.log(step=step, skipped_groups=skipped, reward_mean=sum(rewards_all) / max(len(rewards_all), 1))
                sched.step()
                continue
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            rec = {"step": step, "loss": sum(losses) / len(losses), "reward_mean": sum(rewards_all) / len(rewards_all),
                   "success_rate": sum(succ) / len(succ), "kl": sum(kls) / len(kls), "skipped_groups": skipped,
                   "learning_rate": sched.get_last_lr()[0], "grad_norm": float(gn), "prompts_seen": seen}
            run.log(**rec)
            log.info("step %d/%d reward %.3f success %.2f kl %.4f skipped %d", step, steps, rec["reward_mean"],
                     rec["success_rate"], rec["kl"], skipped)
            if step % cfg["save_every"] == 0 and step < steps:
                save_policy(model, tok, out_dir / f"checkpoint-{step}")
    save_policy(model, tok, out_dir)
    return run.finish(out_dir, base_meta, {"stage": "grpo", "init_adapter": init_adapter, "train_examples": seen,
                                           "steps": steps, "power": power.summary(), "config": {"grpo": cfg}})
