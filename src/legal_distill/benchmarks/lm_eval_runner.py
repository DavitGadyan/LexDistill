"""General-capability regression via EleutherAI lm-evaluation-harness.

Runs the same task list on the base student and on base+adapter so the report
can show "no material regression" (build.md §11). Uses the CLI in a subprocess
so the harness's own dependency pins don't leak into our process.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from ..config import load_yaml, repo_path
from ..telemetry import get_logger

log = get_logger("bench.lm_eval")


def available_tasks() -> set[str]:
    out = subprocess.run(["lm_eval", "ls", "tasks"], capture_output=True, text=True)
    if out.returncode != 0:  # older CLI
        out = subprocess.run(["lm_eval", "--tasks", "list"], capture_output=True, text=True)
    return {line.split("|")[1].strip() for line in out.stdout.splitlines() if line.count("|") >= 2}


def run(model_id: str, adapter: str | None, label: str, tasks: list[str] | None = None, limit: int | None = None,
        load_in_4bit: bool = True) -> dict:
    if not shutil.which("lm_eval"):
        raise RuntimeError("lm_eval not installed (pip install -r requirements-gpu.txt)")
    cfg = load_yaml("benchmarks.yaml")["benchmarks"]["lm_eval"]
    tasks = tasks or cfg["tasks"]
    avail = available_tasks()
    if avail:
        missing = [t for t in tasks if t not in avail]
        if missing:
            log.warning("skipping tasks not in this lm-eval version: %s", missing)
        tasks = [t for t in tasks if t in avail]
    margs = f"pretrained={model_id},dtype=bfloat16"
    if load_in_4bit:
        margs += ",load_in_4bit=True"
    if adapter:
        margs += f",peft={adapter}"
    out_dir = repo_path("reports/lm_eval") / label
    cmd = ["lm_eval", "--model", "hf", "--model_args", margs, "--tasks", ",".join(tasks), "--batch_size", "auto",
           "--output_path", str(out_dir), "--limit", str(limit or cfg["limit"]), "--seed", "42"]
    if cfg.get("apply_chat_template"):
        cmd += ["--apply_chat_template", "--fewshot_as_multiturn"]
    log.info("running: %s", " ".join(cmd))
    subprocess.run(cmd, check=True)
    return collect(out_dir, label)


def collect(out_dir: Path, label: str) -> dict:
    files = sorted(Path(out_dir).rglob("results_*.json"))
    if not files:
        return {}
    res = json.loads(files[-1].read_text())["results"]
    flat = {}
    for task, metrics in res.items():
        # pick the headline metric for each task
        for key in ["exact_match,strict-match", "exact_match,flexible-extract", "prompt_level_strict_acc,none",
                    "acc,none", "acc_norm,none", "exact_match,custom-extract", "exact_match,none"]:
            if key in metrics:
                flat[task] = {"metric": key, "value": metrics[key], "stderr": metrics.get(key.replace(",", "_stderr,"))}
                break
    summary = {"label": label, "results": flat}
    (repo_path("reports/lm_eval") / f"{label}.summary.json").write_text(json.dumps(summary, indent=2))
    return summary
