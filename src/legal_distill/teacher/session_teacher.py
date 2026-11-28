"""File-based teacher channel: a Claude Code session (and its subagents) acts as the teacher.

No ANTHROPIC_API_KEY is needed. Pending jobs are exported to inbox JSONL batches. The session
writes one `{"job_id", "output"}` line per job to the outbox, and `import_outputs` validates each
output with the job's pydantic schema before saving it in the same SQLite Store the API path uses.
Provenance: `request.channel = "claude_code_session"`. Cost is a subscription, not metered API
usage, so `cost_usd` is 0 and the tokens are estimates (`request.tokens_estimated = true`).
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, ValidationError

from ..config import repo_path
from ..telemetry import get_logger
from .anthropic_client import CallResult
from .generator import Store, est_tokens

log = get_logger("teacher.session")
CHANNEL = "claude_code_session"
ROOT = "data/session_teacher"


def _dirs() -> tuple[Path, Path]:
    inbox, outbox = repo_path(f"{ROOT}/inbox"), repo_path(f"{ROOT}/outbox")
    inbox.mkdir(parents=True, exist_ok=True)
    outbox.mkdir(parents=True, exist_ok=True)
    return inbox, outbox


def export_jobs(store: Store, jobs, system: str, batch_size: int = 40, regenerate: bool = False) -> list[Path]:
    """Write pending jobs (tuples from Generator.*_jobs) to inbox batches; return the batch paths."""
    inbox, _ = _dirs()
    pending = [j for j in jobs if regenerate or not store.done(j[0])]
    # Batch by teacher model so each subagent runs on a single model.
    by_model: dict[str, list] = {}
    for j in pending:
        by_model.setdefault(j[3], []).append(j)
    paths = []
    for model, js in by_model.items():
        for b in range(0, len(js), batch_size):
            chunk = js[b:b + batch_size]
            stage = chunk[0][1]
            existing = len(list(inbox.glob(f"{stage}_*.jsonl")))
            p = inbox / f"{stage}_{existing:03d}_{model}.jsonl"
            with open(p, "w", encoding="utf-8") as f:
                for job_id, stg, task_id, mdl, prompt, schema, effort in chunk:
                    f.write(json.dumps({"job_id": job_id, "stage": stg, "task_id": task_id, "model": mdl,
                                        "effort": effort, "schema_name": schema.__name__, "prompt": prompt},
                                       ensure_ascii=False) + "\n")
            paths.append(p)
    # Write the system prompt and schemas once, not per job.
    (inbox / "SYSTEM.txt").write_text(system, encoding="utf-8")
    schemas = {j[5].__name__: j[5].model_json_schema() for j in pending}
    sp = inbox / "SCHEMAS.json"
    old = json.loads(sp.read_text()) if sp.exists() else {}
    sp.write_text(json.dumps({**old, **schemas}, ensure_ascii=False), encoding="utf-8")
    return paths


def import_outputs(store: Store, jobs_index: dict[str, tuple], prompt_version: str,
                   files: list[Path] | None = None, stage: str | None = None) -> dict:
    """Validate outbox lines against each job's schema and save them. Returns counts."""
    inbox, outbox = _dirs()
    # The model actually assigned at export time (it may differ from the config default).
    assigned = {}
    for ip in inbox.glob("*.jsonl"):
        for line in open(ip, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                assigned[r["job_id"]] = r["model"]
    stats = {"ok": 0, "invalid": 0, "unknown_job": 0, "skipped_done": 0}
    for p in files or sorted(outbox.glob(f"{stage}_*.jsonl" if stage else "*.jsonl")):
        for ln, line in enumerate(open(p, encoding="utf-8"), 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                stats["invalid"] += 1
                log.warning("%s:%d bad JSON line: %s", p.name, ln, e)
                continue
            job = jobs_index.get(rec.get("job_id"))
            if job is None:
                stats["unknown_job"] += 1
                continue
            job_id, stage, task_id, model, prompt, schema, effort = job
            model = assigned.get(job_id, model)
            if store.done(job_id):
                stats["skipped_done"] += 1
                continue
            raw = rec.get("output")
            raw_text = raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False)
            parsed, err = _validate(schema, raw)
            usage = {"input_tokens": est_tokens(prompt) + 1200, "output_tokens": est_tokens(raw_text)}
            res = CallResult(model=model, parsed=parsed, raw_text=raw_text, stop_reason="session", usage=usage,
                             cost_usd=0.0, latency_s=0.0, error=err)
            store.save(job_id, stage, task_id, prompt_version,
                       {"model": model, "effort": effort, "prompt": prompt, "channel": CHANNEL,
                        "tokens_estimated": True}, res)
            stats["ok" if err is None else "invalid"] += 1
    return stats


def _validate(schema: type[BaseModel], raw) -> tuple[dict | None, str | None]:
    try:
        obj = json.loads(raw) if isinstance(raw, str) else raw
        return schema.model_validate(obj).model_dump(mode="json"), None
    except (json.JSONDecodeError, ValidationError, TypeError) as e:
        return None, f"parse_failed: {str(e)[:300]}"
