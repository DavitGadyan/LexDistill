"""Aggregate runs into build.md §11 reports + dashboard_data.json.

Inputs (all optional; missing pieces are reported as missing, never filled):
  reports/runs/*.json             ES-ImmTax runs (student + Claude)
  reports/lm_eval/*.summary.json  general benchmarks
  reports/legalbench/*.json       LegalBench subset
  experiments/*/meta.json + trainer_log.jsonl   training runs / curves
  data/raw/teacher.sqlite         teacher + eval API spend
  data/reference/published_scores.yaml          reported (not measured) numbers
"""

from __future__ import annotations

import csv
import json
import re
import sqlite3
import time
from pathlib import Path

import yaml

from ..config import budget_cfg, dataset_cfg, repo_path
from ..telemetry import git_hash, read_jsonl

CLAUDE_NAMES = {"claude-opus-5-5": "Opus 5.5", "claude-sonnet-5-5": "Sonnet 5.5", "claude-haiku-5-5": "Haiku 5.5"}
MODE_NAMES = {"no_think": "no-think", "think": "think", "rag_agent": "RAG agent"}


def describe(label: str, run: dict) -> dict:
    """Map a run label to series / variant for the dashboard."""
    if run.get("kind") == "claude":
        model, effort = label.split("@")
        return {"family": "claude", "series": CLAUDE_NAMES.get(model, model), "variant": effort,
                "display": f"{CLAUDE_NAMES.get(model, model)} ({effort})", "exp": None}
    name, mode = label.split("@")
    m = re.search(r"(E\d+[a-z]?)", name)
    exp = "E0" if name.startswith("base") else (m.group(1) if m else name)
    base = base_display(name) or "Qwen3-4B"  # bare "base" label = the default Qwen3-4B student
    return {"family": "student", "series": f"{base} · {MODE_NAMES.get(mode, mode)}", "variant": exp,
            "display": f"{base} {exp} ({MODE_NAMES.get(mode, mode)})", "exp": exp, "mode": mode, "base": base}


def load_runs() -> list[dict]:
    runs = []
    for p in sorted(repo_path("reports/runs").glob("*.json")):
        r = json.loads(p.read_text())
        if r.get("n"):
            r.update(describe(r["label"], r))
            runs.append(r)
    return runs


# student base checkpoints, matched against run labels / adapter dirs / HF model ids (first match wins)
BASE_NAMES = [(r"deepseek-r1.*qwen3-8b", "DeepSeek-R1 8B"), (r"qwen3[.-]5-9b", "Qwen3.5-9B"), (r"gemma-4-12b", "Gemma-4 12B"),
              (r"ministral-3-8b", "Ministral-3 8B"), (r"glm-4-9b", "GLM-4 9B"), (r"granite-4[.-]2-8b", "Granite-4.2 8B"),
              (r"qwen3-4b-kd", "Qwen3-4B KD"), (r"qwen3-1[.-]7b", "Qwen3-1.7B"), (r"qwen3-14b", "Qwen3-14B"),
              (r"qwen3-8b", "Qwen3-8B"), (r"qwen3-4b", "Qwen3-4B"), (r"phi-4", "Phi-4 14B"),
              (r"mistral-nemo", "Mistral-Nemo 12B"), (r"granite-3[.-]3-8b", "Granite-3.3 8B")]


def base_display(name: str | None) -> str | None:
    low = (name or "").lower()
    return next((d for pat, d in BASE_NAMES if re.search(pat, low)), None)


def _base_name(model_id: str | None, kd: bool = False) -> str | None:
    b = base_display(model_id)
    return f"{b} KD" if b and kd else b


def load_training() -> list[dict]:
    out = []
    for meta_p in sorted(repo_path("experiments").glob("*/meta.json")):
        meta = json.loads(meta_p.read_text())
        curve = read_jsonl(meta_p.parent / "trainer_log.jsonl")
        out.append({"run_id": meta["run_id"], "experiment": meta["experiment"],
                    "train_examples": meta.get("train_examples"), "runtime_s": meta.get("train_runtime_s"),
                    "vram": meta.get("vram"), "power": meta.get("power"), "base": meta.get("base_model_id"),
                    "base_revision": meta.get("base_revision"), "dataset_hash": meta.get("dataset_hash"),
                    "curve": [{k: c.get(k) for k in ("step", "epoch", "loss", "eval_loss", "learning_rate",
                                                     "max_reserved_gb", "max_allocated_gb", "grad_norm") if k in c} for c in curve],
                    "base_name": _base_name(meta.get("base_model_id"), kd=bool(((meta.get("config") or {}).get("kd") or {}).get("enabled"))),
                    # True once train_sft logs completion-only loss per token (older runs summed over grad-accum steps)
                    "loss_per_token": bool(meta.get("loss_per_token"))})
    return out


def api_spend() -> dict:
    db = repo_path(dataset_cfg()["paths"]["db"])
    if not db.exists():
        return {"total_usd": 0.0, "rows": []}
    con = sqlite3.connect(db)
    rows = con.execute("SELECT stage, model, status, COUNT(*), SUM(input_tokens), SUM(output_tokens), SUM(cost_usd) "
                       "FROM calls GROUP BY stage, model, status").fetchall()
    keys = ["stage", "model", "status", "n", "input_tokens", "output_tokens", "cost_usd"]
    rows = [dict(zip(keys, r)) for r in rows]
    return {"total_usd": round(sum(r["cost_usd"] or 0 for r in rows), 4), "rows": rows}


def load_general() -> list[dict]:
    out = []
    for p in sorted(repo_path("reports/lm_eval").glob("*.summary.json")) if repo_path("reports/lm_eval").exists() else []:
        s = json.loads(p.read_text())
        for task, v in s["results"].items():
            out.append({"label": s["label"], "benchmark": task, "value": v["value"], "metric": v["metric"],
                        "stderr": v.get("stderr"), "source": "measured"})
    for p in sorted(repo_path("reports/legalbench").glob("*.json")) if repo_path("reports/legalbench").exists() else []:
        s = json.loads(p.read_text())
        for task, v in s["results"].items():
            out.append({"label": s["label"], "benchmark": f"legalbench:{task}", "value": v["accuracy"],
                        "metric": "accuracy", "source": "measured"})
    return out


def load_reference() -> list[dict]:
    p = repo_path("data/reference/published_scores.yaml")
    if not p.exists():
        return []
    return [r for r in yaml.safe_load(p.read_text())["reference_scores"] if r.get("score") is not None]


def pick_examples(runs: list[dict], k: int = 6) -> list[dict]:
    """Representative correct + failed examples from the best distilled run."""
    students = [r for r in runs if r["family"] == "student" and r["exp"] != "E0" and r["split"] == "test"]
    if not students:
        return []
    # best distilled run of EACH base model (4B, 8B, ...), so every student size has examples
    bests: dict = {}
    for r in students:
        if r.get("comparable") is not False and (r.get("base") not in bests or r["score"] > bests[r.get("base")]["score"]):
            bests[r.get("base")] = r
    items = {it["task"]["task_id"]: it for it in read_jsonl(repo_path(dataset_cfg()["paths"]["test"]))}
    out = []
    for best in sorted(bests.values(), key=lambda r: -r["score"]):
        out += _examples_for(best, items, k)
    return out


def _examples_for(best: dict, items: dict, k: int) -> list[dict]:
    from ..data.schemas import TaskRecord
    from .scoring import score_item

    preds = read_jsonl(repo_path("reports/predictions") / f"{best['label']}__test.jsonl")
    good, bad = [], []
    for p in preds:
        it = items.get(p["task_id"])
        if not it:
            continue
        sc = score_item(TaskRecord(**it["task"]), p.get("answer"), it.get("answer"))
        ex = {"task_id": p["task_id"], "task_type": sc["task_type"], "question": it["task"]["question"],
              "scenario": it["task"]["scenario"], "source_text": it["task"]["source"]["text"][:4000],
              "law_id": it["task"]["source"]["law_id"], "prediction": p.get("answer"), "reference": it.get("answer"),
              "success": sc["success"], "critical": sc["critical"], "model": best["display"]}
        (good if sc["success"] else bad).append(ex)
    return good[: k // 2] + bad[: k - k // 2]


def _comparable(run: dict, counts: dict | None) -> bool:
    """True when the run was scored on the current split size (older runs used a smaller split)."""
    want = (counts or {}).get(run.get("split"))
    return bool(want) and run.get("n") == want


def build(out_dir: str | Path = "reports") -> dict:
    out = repo_path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    training = load_training()
    spend = api_spend()
    general = load_general()
    ds_manifest = repo_path("data/processed/split_manifest.json")
    manifest = json.loads(ds_manifest.read_text()) if ds_manifest.exists() else {}
    validate_summary = repo_path("data/processed/accepted.jsonl").exists()
    pricing = budget_cfg()["pricing_snapshot"]

    data = {
        "meta": {"generated_at": time.strftime("%Y-%m-%d %H:%M"), "synthetic": False, "git_commit": git_hash(),
                 "as_of_date": dataset_cfg()["as_of_date"], "dataset_hash": manifest.get("dataset_hash"),
                 "dataset_counts": manifest.get("counts"), "pricing_snapshot": pricing,
                 "benchmark": "ES-ImmTax (Spanish immigration + autónomo tax)"},
        "runs": [{k: v for k, v in r.items() if k != "meta"} | {"comparable": _comparable(r, manifest.get("counts"))}
                 for r in runs],
        "general": general,
        "reference": load_reference(),
        "training": training,
        "api_spend": spend,
        "examples": pick_examples(runs),
        "economics": {
            "one_time_teacher_cost_usd": round(sum((r["cost_usd"] or 0) for r in spend["rows"] if r["stage"] != "eval"), 4),
            "student_power_w": next((t["power"]["avg_power_w"] for t in training if t.get("power") and t["power"].get("avg_power_w")), None),
            "electricity_usd_per_kwh": budget_cfg()["local"]["electricity_usd_per_kwh"],
        },
    }
    (out / "dashboard_data.json").write_text(json.dumps(data, indent=1, ensure_ascii=False, default=str))
    (out / "metrics.json").write_text(json.dumps({"runs": data["runs"], "general": general}, indent=2, default=str))

    # per-task CSV
    with open(out / "per_task_metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["label", "split", "task_type", "n", "primary", "success_rate", "schema_validity",
                    "critical_error_rate", "macro_f1"])
        for r in runs:
            for tt, d in r["per_task"].items():
                w.writerow([r["label"], r["split"], tt, d["n"], f"{d['primary']:.4f}", f"{d['success_rate']:.4f}",
                            f"{d['schema_validity']:.4f}", f"{d['critical_error_rate']:.4f}",
                            "" if d.get("macro_f1") is None else f"{d['macro_f1']:.4f}"])

    (out / "baseline_vs_distilled.md").write_text(markdown_report(data), encoding="utf-8")
    (out / "cost_report.md").write_text(cost_markdown(data), encoding="utf-8")
    return data


def _f(x, pct=False, nd=3):
    if x is None:
        return "—"
    return f"{100 * x:.1f}%" if pct else f"{x:.{nd}f}"


def markdown_report(d: dict) -> str:
    L = ["# ES-ImmTax: baseline vs distilled vs Claude", "",
         f"Generated {d['meta']['generated_at']} · commit `{d['meta']['git_commit']}` · dataset `{d['meta']['dataset_hash']}` · as-of {d['meta']['as_of_date']}",
         "", "All numbers below are measured by this repository unless marked *reported*. Not legal advice.", ""]
    for split in ["test", "gold", "ood"]:
        rs = [r for r in d["runs"] if r["split"] == split]
        if not rs:
            continue
        L += [f"## Split: {split}", "",
              "| Model | n | Score | Success | Schema | Evidence valid | Unsupp. cit. | Critical err | Abstain recall | False abstain | ECE | p50 s | p95 s | $/1k |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in sorted(rs, key=lambda r: -r["score"]):
            L.append(f"| {r['display']} | {r['n']} | {_f(r['score'], True)} | {_f(r['success_rate'], True)} | "
                     f"{_f(r['schema_validity'], True)} | {_f(r['evidence_validity'], True)} | "
                     f"{_f(r['unsupported_citation_rate'], True)} | {_f(r['critical_error_rate'], True)} | "
                     f"{_f(r.get('abstention_recall'), True)} | {_f(r.get('false_abstention_rate'), True)} | "
                     f"{_f(r.get('ece'))} | {_f(r.get('latency_p50_s'), nd=2)} | {_f(r.get('latency_p95_s'), nd=2)} | "
                     f"{_f(r.get('cost_per_1k_requests_usd'), nd=2)} |")
        L.append("")
        # thresholds (build.md §11)
        base = next((r for r in rs if r.get("exp") == "E0" and r.get("mode") == "no_think"), None)
        dist = [r for r in rs if r["family"] == "student" and r.get("exp") not in (None, "E0") and r.get("mode") == "no_think"]
        if base and dist:
            best = max(dist, key=lambda r: r["score"])
            L += ["### Acceptance checks (pilot targets — reported, not promised)", ""]
            elig_b = base["per_task"].get("eligibility_assessment", {}).get("macro_f1")
            elig_d = best["per_task"].get("eligibility_assessment", {}).get("macro_f1")
            checks = [
                ("JSON/schema validity ≥ 99%", best["schema_validity"] >= 0.99, _f(best["schema_validity"], True)),
                ("Evidence quote validity ≥ 98%", (best["evidence_validity"] or 0) >= 0.98, _f(best["evidence_validity"], True)),
                ("Eligibility macro-F1 +10pp vs base",
                 elig_b is not None and elig_d is not None and elig_d - elig_b >= 0.10,
                 f"{_f(elig_b, True)} → {_f(elig_d, True)}"),
                ("Unsupported citation rate = 0 (gold split)", split != "gold" or best["unsupported_citation_rate"] == 0,
                 _f(best["unsupported_citation_rate"], True)),
            ]
            for name, ok, val in checks:
                L.append(f"- {'PASS' if ok else 'FAIL'} — {name}: {val}")
            L += ["", f"Critical error types ({best['display']}): `{best.get('critical_error_types', {})}`", ""]
    if d["general"]:
        L += ["## General benchmarks (regression check)", "", "| Run | Benchmark | Metric | Value |", "|---|---|---|---|"]
        for g in d["general"]:
            L.append(f"| {g['label']} | {g['benchmark']} | {g['metric']} | {_f(g['value'], True)} |")
        L.append("")
    if d["training"]:
        L += ["## Training runs (QLoRA adapters)", "", "| Run | Exp | Train ex. | Runtime | Peak reserved VRAM | Avg power |", "|---|---|---|---|---|---|"]
        for t in d["training"]:
            L.append(f"| {t['run_id']} | {t['experiment']} | {t['train_examples']} | {_f(t['runtime_s'], nd=0)} s | "
                     f"{(t.get('vram') or {}).get('max_reserved_gb', '—')} GB | {(t.get('power') or {}).get('avg_power_w', '—')} W |")
        L.append("")
    if d["examples"]:
        L += ["## Representative examples", ""]
        for e in d["examples"]:
            L += [f"### {'✅' if e['success'] else '❌'} {e['task_type']} — {e['task_id']}", f"**Q:** {e['question']}", "",
                  f"**Model answer:** {((e['prediction'] or {}).get('answer') or '(unparseable)')}", "",
                  f"**Reference:** {((e['reference'] or {}).get('answer') or '')}", "",
                  f"Critical: {e['critical'] or 'none'}", ""]
    L += ["## Error taxonomy & recommendations", "",
          "See `critical_error_types` per run. Typical levers: more examples for the weakest task type; "
          "lower `chunk_chars` if evidence quotes drift; add calculator tool (RAG-agent mode) for arithmetic; "
          "teach abstention with more regional (foral/Canarias) cases.", ""]
    return "\n".join(L)


def cost_markdown(d: dict) -> str:
    s = d["api_spend"]
    L = ["# Cost report", "", f"Pricing snapshot: {d['meta']['pricing_snapshot']['source']} (checked {d['meta']['pricing_snapshot']['checked_on']})", "",
         f"**Total Claude API spend (from API-reported usage): ${s['total_usd']:.2f}**", "",
         "| Stage | Model | Status | Calls | Input tok | Output tok (incl. thinking) | Cost $ |", "|---|---|---|---|---|---|---|"]
    for r in s["rows"]:
        L.append(f"| {r['stage']} | {r['model']} | {r['status']} | {r['n']} | {r['input_tokens']} | {r['output_tokens']} | {(r['cost_usd'] or 0):.3f} |")
    e = d["economics"]
    L += ["", "## Local student", "",
          f"- Measured average GPU power during training: {e['student_power_w'] or 'not measured'} W",
          f"- Electricity price: {e['electricity_usd_per_kwh'] or 'not set (configs/cost_budget.yaml → local.electricity_usd_per_kwh)'}",
          "- Local inference has no per-token API charge but does incur electricity, hardware depreciation and maintenance; "
          "these are not invented here.", "",
          "## Break-even", "", "Use `lexdistill breakeven` or the dashboard calculator:",
          "`break_even_requests = one_time_cost / (teacher_cost_per_request − student_cost_per_request)` (only when the denominator > 0).",
          f"One-time teacher cost so far: ${e['one_time_teacher_cost_usd']:.2f}"]
    return "\n".join(L)
