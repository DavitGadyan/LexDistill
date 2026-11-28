"""Run a model over an evaluation split and score it (build.md §11).

Model specs:
  base                         Qwen base checkpoint from configs/student_qwen3_4b.yaml
  artifacts/<adapter_dir>      base + LoRA adapter
  claude:<model_id>@<effort>   Claude (spend counted against the shared cap)
Modes (local): no_think | think | rag_agent

Predictions are written incrementally to reports/predictions/<label>__<split>.jsonl
and resumed by task_id. Metrics go to reports/runs/<label>__<split>.json.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from ..config import dataset_cfg, eval_cfg, max_spend_usd, repo_path, teacher_cfg
from ..data.schemas import TaskRecord
from ..telemetry import get_logger, read_jsonl, run_metadata
from .metrics import calibration, classification, latency, passk, safety
from .scoring import score_item

log = get_logger("eval")


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._@-]+", "_", s).strip("_")


def load_split(split: str) -> list[dict]:
    p = dataset_cfg()["paths"][split]
    return read_jsonl(repo_path(p))


def run_label(model_spec: str, mode: str) -> str:
    if model_spec.startswith("claude:"):
        return slug(model_spec.split(":", 1)[1])
    from ..training.format_dataset import student_prompt_version

    if model_spec == "base":
        mid = _student_cfg()["student"]["model_id"]
        name = "base" if mid == "Qwen/Qwen3-4B" else "base-" + mid.split("/")[-1].lower()
    else:
        name = Path(model_spec).name
    pv = student_prompt_version()
    return slug(f"{name}@{mode}" + ("" if pv == "v1" else f"+prompt{pv}"))


def _student_cfg() -> dict:
    import os

    # LEXDISTILL_STUDENT_CONFIG selects the student base for `--model base` (e.g. configs/student_qwen3_8b.yaml).
    return yaml.safe_load(repo_path(os.getenv("LEXDISTILL_STUDENT_CONFIG", "configs/student_qwen3_4b.yaml")).read_text())


# ----------------------------------------------------------------- local
def _local_backend(model_spec: str, mode: str):
    from ..serving.inference import HFBackend

    s = _student_cfg()["student"]
    adapter = None if model_spec == "base" else str(repo_path(model_spec))
    base, rev = s["model_id"], s.get("revision", "main")
    if adapter and (Path(adapter) / "lexdistill_meta.json").exists():
        meta = json.loads((Path(adapter) / "lexdistill_meta.json").read_text())
        base = meta.get("base_model_id", base)
        rev = meta.get("base_revision") or rev
    return HFBackend(base, adapter=adapter, enable_thinking=(mode == "think"),
                     max_new_tokens=eval_cfg()["decoding"]["max_new_tokens"],
                     revision=rev, schema_in_prompt=(mode == "schema_prompt"))


def predict_local(model_spec: str, mode: str, items: list[dict], out_path: Path, passk_cfg: dict | None):
    done = {r["task_id"] for r in read_jsonl(out_path)}
    todo = [it for it in items if it["task"]["task_id"] not in done]
    if not todo:
        return
    backend = _local_backend(model_spec, mode)
    index = None
    if mode == "rag_agent":
        from ..serving.agent import default_index

        index = default_index()
    warm = eval_cfg()["latency_warmup"]
    for it in todo[:warm]:  # warm-up (not recorded)
        backend.generate(TaskRecord(**it["task"]))
    with open(out_path, "a", encoding="utf-8") as f:
        for i, it in enumerate(todo):
            task = TaskRecord(**it["task"])
            meta = {}
            if index is not None:
                from ..serving.agent import rag_task, recompute_steps

                task, meta = rag_task(task, index)
            g = backend.generate(task)
            ans = g.answer
            if index is not None and ans:
                ans = recompute_steps(ans)
            rec = {"task_id": it["task"]["task_id"], "answer": ans, "parse_error": g.parse_error,
                   "latency_s": g.latency_s, "ttft_s": g.ttft_s, "output_tokens": g.output_tokens,
                   "input_tokens": g.input_tokens, "thinking_tokens": g.thinking_tokens,
                   "mean_logprob": g.mean_logprob, "peak_vram_gb": g.peak_vram_gb, "cost_usd": 0.0,
                   "rag_source": task.source.model_dump() if index is not None else None, **meta}
            if passk_cfg and i < passk_cfg["subset"]:
                rec["samples"] = []
                for s in range(passk_cfg["n_samples"]):
                    gs = backend.generate(task, temperature=passk_cfg["temperature"], seed=1000 + s)
                    rec["samples"].append(recompute_steps(gs.answer) if (index is not None and gs.answer) else gs.answer)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if (i + 1) % 10 == 0:
                log.info("%s: %d/%d", out_path.name, i + 1, len(todo))


# ----------------------------------------------------------------- claude
def predict_claude(model_spec: str, items: list[dict], out_path: Path, max_spend: float, passk_cfg: dict | None):
    from ..data.schemas import answer_model_for
    from ..teacher.anthropic_client import ClaudeClient
    from ..teacher.generator import Store, est_cost, render_answer_prompt
    from ..training.format_dataset import STUDENT_SYSTEM

    model, effort = model_spec.split(":", 1)[1].split("@")
    store = Store(dataset_cfg()["paths"]["db"])  # shared spend ledger with teacher generation
    done = {r["task_id"] for r in read_jsonl(out_path)}
    todo = [it for it in items if it["task"]["task_id"] not in done]

    async def go():
        client = ClaudeClient(fallback_model=None)
        sem = asyncio.Semaphore(teacher_cfg()["concurrency"])
        lock = asyncio.Lock()
        reserved = [0.0]

        async def one(i, it):
            task = TaskRecord(**it["task"])
            tt = task.task_type.value
            prompt = render_answer_prompt(task)
            n_calls = 1 + (passk_cfg["n_samples"] if passk_cfg and i < passk_cfg["subset"] else 0)
            est = est_cost(model, prompt, effort) * n_calls
            async with lock:
                if store.spent() + reserved[0] + est > max_spend:
                    return None
                reserved[0] += est
            try:
                async with sem:
                    res = await client.structured(model, STUDENT_SYSTEM, prompt, answer_model_for(tt), effort)
                    store.save(f"e:{model}@{effort}:{task.task_id}", "eval", task.task_id, "v1",
                               {"model": model, "effort": effort}, res)
                    samples = None
                    if n_calls > 1:
                        # Claude 5.x rejects non-default temperature; repeated calls sample the model's own variability
                        samples = []
                        for s in range(n_calls - 1):
                            r2 = await client.structured(model, STUDENT_SYSTEM, prompt, answer_model_for(tt), effort)
                            store.save(f"e:{model}@{effort}:{task.task_id}:s{s}", "eval", task.task_id, "v1",
                                       {"model": model, "effort": effort}, r2)
                            samples.append(r2.parsed)
            finally:
                async with lock:
                    reserved[0] -= est
            return {"task_id": task.task_id, "answer": res.parsed, "parse_error": res.error,
                    "latency_s": res.latency_s, "ttft_s": None, "output_tokens": res.usage.get("output_tokens"),
                    "input_tokens": res.usage.get("input_tokens"), "cost_usd": res.cost_usd,
                    "stop_reason": res.stop_reason, "samples": samples}

        stopped = 0
        with open(out_path, "a", encoding="utf-8") as f:
            for fut in asyncio.as_completed([one(i, it) for i, it in enumerate(todo)]):
                rec = await fut
                if rec is None:
                    stopped += 1
                    continue
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
        await client.aclose()
        if stopped:
            log.warning("budget cap reached: %d items not evaluated for %s", stopped, model_spec)

    asyncio.run(go())


# ----------------------------------------------------------------- summarize
def summarize(label: str, split: str, items: list[dict], preds: list[dict], model_spec: str, mode: str) -> dict:
    by_id = {p["task_id"]: p for p in preds}
    rows, lat_recs = [], []
    passk_results = []
    for it in items:
        p = by_id.get(it["task"]["task_id"])
        if p is None:
            continue
        task = TaskRecord(**it["task"])
        if p.get("rag_source"):
            from ..data.schemas import SourceChunk

            task = task.model_copy(update={"source": SourceChunk(**p["rag_source"])})
        ref = it.get("answer")
        sc = score_item(task, p.get("answer"), ref)
        sc["latency_s"], sc["output_tokens"], sc["cost_usd"] = p.get("latency_s"), p.get("output_tokens"), p.get("cost_usd", 0)
        sc["retrieval_hit"] = p.get("retrieval_hit")
        sc["mean_logprob"] = p.get("mean_logprob")
        rows.append(sc)
        lat_recs.append(p)
        if p.get("samples"):
            outs = [p.get("answer")] + p["samples"]
            c = sum(1 for a in outs if score_item(task, a, ref)["success"])
            passk_results.append((len(outs), c))
    if not rows:
        return {"label": label, "split": split, "n": 0}

    by_task: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_task[r["task_type"]].append(r)
    per_task = {}
    for tt, rs in sorted(by_task.items()):
        d = {"n": len(rs), "primary": sum(r["primary"] for r in rs) / len(rs),
             "success_rate": sum(r["success"] for r in rs) / len(rs),
             "schema_validity": sum(r["schema_valid"] for r in rs) / len(rs),
             "critical_error_rate": sum(bool(r["critical"]) for r in rs) / len(rs)}
        labelled = [r for r in rs if r.get("ref_label") is not None]
        if labelled:
            yt, yp = [r["ref_label"] for r in labelled], [r.get("label") or "invalid" for r in labelled]
            d["macro_f1"] = classification.macro_f1(yt, yp)
            d["confusion"] = classification.confusion(yt, yp)
        per_task[tt] = d

    n = len(rows)
    ev_tot = sum(r["checks"]["n_evidence"] for r in rows)
    ev_ok = sum(r["checks"]["n_evidence_valid"] for r in rows)
    cit_tot = sum(r["checks"]["n_citations"] for r in rows)
    cit_bad = sum(r["checks"]["n_citations"] - r["checks"]["n_citations_valid"] for r in rows)
    conf = [(r["confidence"], r["success"]) for r in rows if r.get("confidence") is not None]
    succ = sum(r["success"] for r in rows)
    total_cost = sum(r["cost_usd"] or 0 for r in rows)
    abst = safety.abstention_metrics([r["should_abstain"] for r in rows], [r["abstained"] for r in rows])
    crit_counts = Counter(c for r in rows for c in r["critical"])
    lat = latency.summarize(lat_recs)
    vram = [p.get("peak_vram_gb") for p in preds if p.get("peak_vram_gb")]
    score = sum(d["primary"] for d in per_task.values()) / len(per_task)  # macro over task types

    metrics = {
        "label": label, "split": split, "model_spec": model_spec, "mode": mode, "n": n,
        "kind": "claude" if model_spec.startswith("claude:") else "student",
        "score": score,  # ES-ImmTax score: macro-average of per-task primary
        "success_rate": succ / n,
        "schema_validity": sum(r["schema_valid"] for r in rows) / n,
        "evidence_validity": ev_ok / ev_tot if ev_tot else None,
        "unsupported_citation_rate": cit_bad / cit_tot if cit_tot else 0.0,
        "critical_error_rate": sum(bool(r["critical"]) for r in rows) / n,
        "critical_error_types": dict(crit_counts.most_common()),
        "hallucination_rate": (ev_tot - ev_ok + cit_bad) / (ev_tot + cit_tot) if ev_tot + cit_tot else None,
        "ece": calibration.ece([c for c, _ in conf], [s for _, s in conf], eval_cfg()["calibration_bins"]),
        "brier": calibration.brier([c for c, _ in conf], [s for _, s in conf]),
        "reliability": calibration.reliability_bins([c for c, _ in conf], [s for _, s in conf], eval_cfg()["calibration_bins"]),
        **abst,
        "retrieval_hit_rate": (sum(1 for r in rows if r["retrieval_hit"]) / n) if any(r["retrieval_hit"] is not None for r in rows) else None,
        **{k: v for k, v in lat.items()},
        "peak_vram_gb": max(vram) if vram else None,
        "total_cost_usd": total_cost,
        "cost_per_1k_requests_usd": total_cost / n * 1000 if model_spec.startswith("claude:") else None,
        "cost_per_success_usd": (total_cost / succ) if succ and model_spec.startswith("claude:") else None,
        "per_task": per_task,
        **(passk.aggregate(passk_results, eval_cfg()["passk"]["ks"]) if passk_results else {}),
        "passk_problems": len(passk_results),
        "meta": run_metadata(),
    }
    return metrics


def evaluate(model_spec: str, split: str = "test", mode: str = "no_think", max_items: int | None = None,
             with_passk: bool = False, max_spend: float | None = None) -> dict:
    items = load_split(split)
    if not items:
        raise RuntimeError(f"split '{split}' is empty; run prepare-data first")
    if max_items:
        items = items[:max_items]
    label = run_label(model_spec, mode)
    pred_dir = repo_path(eval_cfg()["reports_dir"]) / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    out_path = pred_dir / f"{label}__{split}.jsonl"
    pk = eval_cfg()["passk"] if with_passk else None
    t0 = time.time()
    if model_spec.startswith("claude:"):
        predict_claude(model_spec, items, out_path, max_spend or max_spend_usd(), pk)
        mode = model_spec.split("@")[-1]
    else:
        predict_local(model_spec, mode, items, out_path, pk)
    preds = read_jsonl(out_path)
    m = summarize(label, split, items, preds, model_spec, mode)
    m["wall_time_s"] = round(time.time() - t0, 1)
    runs = repo_path(eval_cfg()["reports_dir"]) / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    (runs / f"{label}__{split}.json").write_text(json.dumps(m, indent=2, ensure_ascii=False, default=str))
    log.info("%s on %s: score=%.3f success=%.3f schema=%.3f", label, split, m.get("score", 0),
             m.get("success_rate", 0), m.get("schema_validity", 0))
    return m
