"""Resumable, budget-capped teacher generation (build.md §7).

Stages
  questions : bulk teacher writes fictional scenarios+questions per BOE chunk
  answers   : teacher answers each TaskRecord with the task's JSON schema
              (gold model for `gold_fraction` of tasks + all "hard" ones)
  critique  : cheap judge model audits each answer (triage signal only)

Every call is checkpointed in SQLite keyed by job_id; successful jobs are never
re-sent unless --regenerate. A request is not sent if the estimated cost would
push total spend (all stages, from the DB) over the cap.
"""

from __future__ import annotations

import asyncio
import json
import random
import sqlite3
import time
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

import yaml

from ..config import budget_cfg, dataset_cfg, repo_path, teacher_cfg
from ..data.schemas import Critique, GeneratedItems, TASK_TYPES, TaskRecord, answer_model_for
from ..economics.pricing import cost_usd
from ..telemetry import get_logger, read_jsonl

log = get_logger("teacher.generator")
LLM_TASK_TYPES = [t for t in TASK_TYPES if t not in ("tax_computation", "deadline_calendar")]


class BudgetExceeded(RuntimeError):
    pass


# ------------------------------------------------------------------ storage
class Store:
    def __init__(self, path: str | Path):
        self.path = repo_path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.execute(
            """CREATE TABLE IF NOT EXISTS calls(
                job_id TEXT PRIMARY KEY, stage TEXT, task_id TEXT, model TEXT, prompt_version TEXT,
                status TEXT, request TEXT, raw_text TEXT, parsed TEXT, stop_reason TEXT,
                input_tokens INT, output_tokens INT, cache_read INT, cost_usd REAL,
                latency_s REAL, error TEXT, fallback_used INT, ts REAL)"""
        )
        self.db.commit()

    def done(self, job_id: str) -> bool:
        r = self.db.execute("SELECT status FROM calls WHERE job_id=?", (job_id,)).fetchone()
        return bool(r and r[0] == "ok")

    def spent(self) -> float:
        return float(self.db.execute("SELECT COALESCE(SUM(cost_usd),0) FROM calls").fetchone()[0])

    def save(self, job_id, stage, task_id, prompt_version, request, res) -> None:
        self.db.execute(
            "INSERT OR REPLACE INTO calls VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (job_id, stage, task_id, res.model, prompt_version, "ok" if res.error is None else "error",
             json.dumps(request, ensure_ascii=False), res.raw_text,
             json.dumps(res.parsed, ensure_ascii=False) if res.parsed is not None else None,
             res.stop_reason, res.usage.get("input_tokens", 0), res.usage.get("output_tokens", 0),
             res.usage.get("cache_read_input_tokens", 0), res.cost_usd, res.latency_s, res.error,
             int(res.fallback_used), time.time()),
        )
        self.db.commit()

    def rows(self, stage: str, status: str = "ok") -> list[dict]:
        cur = self.db.execute("SELECT * FROM calls WHERE stage=? AND status=?", (stage, status))
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]

    def summary(self) -> list[dict]:
        cur = self.db.execute(
            "SELECT stage, model, status, COUNT(*), SUM(input_tokens), SUM(output_tokens), SUM(cost_usd), AVG(latency_s) "
            "FROM calls GROUP BY stage, model, status"
        )
        keys = ["stage", "model", "status", "n", "input_tokens", "output_tokens", "cost_usd", "avg_latency_s"]
        return [dict(zip(keys, r)) for r in cur.fetchall()]


# ------------------------------------------------------------------ prompts
def _read(p: str) -> str:
    return repo_path(p).read_text(encoding="utf-8")


def task_instructions() -> dict[str, str]:
    return yaml.safe_load(_read("prompts/task_instructions.yaml"))


def render_answer_prompt(t: TaskRecord) -> str:
    return _read("prompts/answer_task.txt").format(
        task_type=t.task_type.value if hasattr(t.task_type, "value") else t.task_type,
        task_instructions=task_instructions()[str(t.task_type.value if hasattr(t.task_type, "value") else t.task_type)],
        as_of_date=t.as_of_date, language=t.language, law_id=t.source.law_id, law_title=t.source.law_title,
        version_date=t.source.version_date, url=t.source.url, source_text=t.source.text,
        scenario=t.scenario or "(none)", question=t.question,
    )


def render_question_prompt(chunk, n: int) -> str:
    return _read("prompts/question_generation.txt").format(
        law_id=chunk.law_id, law_title=chunk.law_title, source_text=chunk.text, n=n,
        task_types=", ".join(LLM_TASK_TYPES),
    )


def render_critique_prompt(t: TaskRecord, answer: dict) -> str:
    return _read("prompts/critique.txt").format(
        law_id=t.source.law_id, source_text=t.source.text, scenario=t.scenario, question=t.question,
        answer_json=json.dumps(answer, ensure_ascii=False, indent=1),
    )


def est_tokens(text: str) -> int:
    # ~3.6 chars/token for Spanish legal text with the Claude 5.x tokenizer (conservative).
    return int(len(text) / 3.2) + 50


def est_cost(model: str, prompt: str, effort: str, out_tokens: int | None = None) -> float:
    est = budget_cfg()["estimation"]
    mult = est["thinking_output_multiplier"].get(effort, 1.5)
    out = out_tokens or est["avg_output_tokens"]
    return cost_usd(model, est_tokens(prompt) + 1200, int(out * mult))  # +1200 system/schema


# ------------------------------------------------------------------ runner
class Generator:
    def __init__(self, max_spend_usd: float, dry_run: bool = False, regenerate: bool = False):
        self.cfg = teacher_cfg()
        self.ds = dataset_cfg()
        self.store = Store(self.ds["paths"]["db"])
        self.cap = max_spend_usd
        self.dry_run = dry_run
        self.regenerate = regenerate
        self.system = _read(self.cfg["system_prompt"])
        self.pv = self.cfg["prompt_version"]
        self._reserved = 0.0
        self._lock = asyncio.Lock()
        self.client = None
        if not dry_run:
            from .anthropic_client import ClaudeClient

            self.client = ClaudeClient(self.cfg["max_retries"], self.cfg["backoff_base_s"], self.cfg["backoff_max_s"],
                                       self.cfg["requests_per_minute"], self.cfg["fallback_model"])

    async def _reserve(self, est: float) -> None:
        async with self._lock:
            if self.store.spent() + self._reserved + est > self.cap:
                raise BudgetExceeded(
                    f"next request (~${est:.3f}) would exceed cap ${self.cap:.2f} "
                    f"(spent ${self.store.spent():.2f}, in flight ${self._reserved:.2f})"
                )
            self._reserved += est

    async def _release(self, est: float) -> None:
        async with self._lock:
            self._reserved -= est

    async def _job(self, job_id, stage, task_id, model, prompt, schema, effort, sem, plan):
        if self.store.done(job_id) and not self.regenerate:
            return "skipped"
        est = est_cost(model, prompt, effort)
        if self.dry_run:
            plan.append({"job_id": job_id, "stage": stage, "model": model, "est_cost_usd": est,
                         "est_input_tokens": est_tokens(prompt) + 1200})
            return "planned"
        await self._reserve(est)
        try:
            async with sem:
                res = await self.client.structured(model, self.system, prompt, schema, effort, self.cfg["max_tokens"])
            self.store.save(job_id, stage, task_id, self.pv, {"model": model, "effort": effort, "prompt": prompt}, res)
            if res.error:
                log.warning("%s %s: %s", stage, job_id, res.error)
            return "ok" if res.error is None else "error"
        finally:
            await self._release(est)

    async def _run(self, jobs: Iterable[tuple]) -> dict:
        sem = asyncio.Semaphore(self.cfg["concurrency"])
        plan: list[dict] = []
        coros = [self._job(*j, sem=sem, plan=plan) for j in jobs]
        stats: dict[str, int] = {}
        budget_hit = None
        for fut in asyncio.as_completed(coros):
            try:
                s = await fut
            except BudgetExceeded as e:
                budget_hit = str(e)
                s = "budget_stop"
            stats[s] = stats.get(s, 0) + 1
        out = {"stats": stats, "spent_usd": round(self.store.spent(), 4)}
        if self.dry_run:
            out["planned_cost_usd"] = round(sum(p["est_cost_usd"] for p in plan), 4)
            out["planned_jobs"] = len(plan)
        if budget_hit:
            out["budget_stop"] = budget_hit
        return out

    # -------------------------------------------------------------- stages
    def question_jobs(self, chunks, per_chunk: int):
        for c in chunks:
            prompt = render_question_prompt(c, per_chunk)
            yield (f"q:{self.pv}:{c.chunk_id}", "questions", c.chunk_id, self.cfg["bulk_model"], prompt,
                   GeneratedItems, "low")

    def answer_jobs(self, tasks: list[TaskRecord], seed: int = 42):
        rng = random.Random(seed)
        for t in tasks:
            tt = t.task_type.value if hasattr(t.task_type, "value") else t.task_type
            gold = (self.cfg.get("hard_always_gold", True) and t.difficulty == "hard") or rng.random() < self.cfg["gold_fraction"]
            model = self.cfg["gold_model"] if gold else self.cfg["bulk_model"]
            effort = self.cfg["gold_effort"] if gold else self.cfg["bulk_effort"]
            yield (f"a:{self.pv}:{t.task_id}", "answers", t.task_id, model, render_answer_prompt(t),
                   answer_model_for(tt), effort)

    def critique_jobs(self, tasks_by_id: dict[str, TaskRecord]):
        for row in self.store.rows("answers"):
            t = tasks_by_id.get(row["task_id"])
            if t is None or not row["parsed"]:
                continue
            prompt = render_critique_prompt(t, json.loads(row["parsed"]))
            yield (f"c:{self.pv}:{t.task_id}", "critique", t.task_id, self.cfg["judge_model"], prompt, Critique,
                   self.cfg["judge_effort"])

    def run(self, jobs) -> dict:
        async def go():
            try:
                return await self._run(list(jobs))
            finally:
                if self.client:
                    await self.client.aclose()

        return asyncio.run(go())


def questions_to_tasks(store: Store, chunks_by_id: dict, as_of: str) -> list[TaskRecord]:
    """Turn stage-'questions' outputs into TaskRecords (one per generated item)."""
    out = []
    for row in store.rows("questions"):
        chunk = chunks_by_id.get(row["task_id"])
        if chunk is None or not row["parsed"]:
            continue
        for i, it in enumerate(json.loads(row["parsed"])["items"]):
            if it["task_type"] not in LLM_TASK_TYPES:
                continue
            out.append(TaskRecord(
                task_id=f"{chunk.chunk_id}:{i}", task_type=it["task_type"], language=it["language"],
                question=it["question"], scenario=it["scenario"], source=chunk,
                template_family=f"{chunk.law_id}:{it['task_type']}", as_of_date=as_of,
                difficulty=it["difficulty"], origin="llm_question:" + row["model"],
            ))
    return out


def load_tasks(path: str | Path | None = None) -> list[TaskRecord]:
    return [TaskRecord(**r) for r in read_jsonl(repo_path(path or dataset_cfg()["paths"]["tasks"]))]


def export_raw(store: Store, out_path: str | Path) -> int:
    """Write answers (+critique) to data/raw/teacher.jsonl for validation."""
    crit = {r["task_id"]: json.loads(r["parsed"]) for r in store.rows("critique") if r["parsed"]}
    rows = []
    for r in store.rows("answers"):
        rows.append({
            "task_id": r["task_id"], "model": r["model"], "prompt_version": r["prompt_version"],
            "answer": json.loads(r["parsed"]) if r["parsed"] else None, "raw_text": r["raw_text"],
            "usage": {"input_tokens": r["input_tokens"], "output_tokens": r["output_tokens"]},
            "cost_usd": r["cost_usd"], "latency_s": r["latency_s"], "stop_reason": r["stop_reason"],
            "fallback_used": bool(r["fallback_used"]), "critique": crit.get(r["task_id"]), "ts": r["ts"],
            "teacher_channel": json.loads(r["request"] or "{}").get("channel", "anthropic_api"),
        })
    out = repo_path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)
