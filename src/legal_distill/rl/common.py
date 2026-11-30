"""Run bookkeeping shared by DPO and GRPO, matching what train_sft writes so report/dashboard pick them up:
experiments/<run_id>/{meta.json,trainer_log.jsonl} and <adapter>/lexdistill_meta.json."""

from __future__ import annotations

import json
import time
from pathlib import Path

from ..config import repo_path
from ..telemetry import new_run_id, run_metadata
from ..training.gpu_utils import vram_snapshot


class RunLog:
    def __init__(self, experiment: str):
        self.run_id = new_run_id(experiment)
        self.experiment = experiment
        self.dir = repo_path("experiments") / self.run_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.dir / "trainer_log.jsonl"
        self.t0 = time.time()

    def log(self, **rec) -> None:
        with open(self.log_path, "a") as f:
            f.write(json.dumps({**rec, **vram_snapshot(), "ts": time.time()}, default=float) + "\n")

    def finish(self, out_dir: Path, base_meta: dict, extra: dict) -> dict:
        meta = run_metadata({"run_id": self.run_id, "experiment": self.experiment, "adapter_dir": str(out_dir),
                             "base_model_id": base_meta.get("base_model_id"),
                             "base_revision": base_meta.get("base_revision"),
                             "dataset_hash": base_meta.get("dataset_hash"),
                             "train_runtime_s": round(time.time() - self.t0, 1), "vram": vram_snapshot(),
                             "loss_per_token": True, **extra})
        (self.dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
        (Path(out_dir) / "lexdistill_meta.json").write_text(json.dumps(meta, indent=2, default=str))
        return meta


def optimizer(model, lr: float, total_steps: int, warmup_steps: int):
    import torch
    from transformers import get_cosine_schedule_with_warmup

    params = [p for p in model.parameters() if p.requires_grad]
    try:
        import bitsandbytes as bnb

        opt = bnb.optim.PagedAdamW8bit(params, lr=lr, weight_decay=0.0) if torch.cuda.is_available() \
            else torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    except ImportError:
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    return opt, get_cosine_schedule_with_warmup(opt, warmup_steps, max(total_steps, 1)), params


def save_policy(model, tok, out_dir: Path) -> None:
    from .policy import POLICY

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir), selected_adapters=[POLICY])
    tok.save_pretrained(str(out_dir))
