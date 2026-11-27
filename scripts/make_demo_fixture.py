"""Write fixtures/demo_dashboard_data.json — SYNTHETIC numbers for building and
testing the dashboard UI before real runs exist. Every value here is invented;
meta.synthetic=true makes the dashboard show a red "SYNTHETIC DEMO" banner.
Real reports are produced only by `lexdistill report` from measured runs."""

import json
import random
from pathlib import Path

rng = random.Random(7)
TASKS = ["statute_qa", "eligibility_assessment", "document_checklist", "status_transition", "deadline_calendar",
         "tax_computation", "issue_spotting_abstention"]
MODES = {"no_think": "no-think", "think": "think", "rag_agent": "RAG agent"}


def per_task(base):
    out = {}
    for t in TASKS:
        p = min(0.99, max(0.02, base + rng.uniform(-0.18, 0.18)))
        out[t] = {"n": rng.randint(18, 40), "primary": p, "success_rate": p * rng.uniform(0.85, 1.0),
                  "schema_validity": min(1, 0.6 + base * 0.45), "critical_error_rate": max(0, 0.35 - base * 0.35)}
    return out


def rel(ece):
    bins = []
    for i in range(10):
        c = (i + 0.5) / 10
        bins.append({"lo": i / 10, "hi": (i + 1) / 10, "n": rng.randint(0, 30) if i > 3 else rng.randint(0, 5),
                     "conf": c, "acc": max(0, min(1, c - ece * rng.uniform(0.5, 1.8)))})
    return bins


def run(label, display, family, series, variant, score, lat, cost, vram, out_tok, split, exp=None, mode=None):
    lat_cdf = sorted(max(0.2, rng.gauss(lat, lat * 0.35)) for _ in range(60))
    ece = rng.uniform(0.04, 0.25)
    p1 = score * 0.95
    return {"label": label, "display": display, "family": family, "series": series, "variant": variant, "exp": exp,
            "mode": mode, "split": split, "kind": "claude" if family == "claude" else "student", "n": 180,
            "score": score, "success_rate": score * 0.93, "schema_validity": min(1, 0.55 + score * 0.5),
            "evidence_validity": min(1, 0.6 + score * 0.42), "unsupported_citation_rate": max(0, 0.2 - score * 0.2),
            "critical_error_rate": max(0.0, 0.4 - score * 0.4), "hallucination_rate": max(0.0, 0.3 - score * 0.3),
            "ece": ece, "brier": ece + 0.12, "reliability": rel(ece),
            "abstention_recall": min(1, score + 0.05), "false_abstention_rate": rng.uniform(0.02, 0.15),
            "latency_p50_s": lat, "latency_p95_s": lat * 1.9, "ttft_p50_s": None if family == "claude" else lat * 0.04,
            "tpot_p50_ms": None if family == "claude" else 21.0, "tokens_per_s_p50": out_tok / lat,
            "output_tokens_mean": out_tok, "latency_cdf": lat_cdf, "peak_vram_gb": vram,
            "cost_per_1k_requests_usd": cost, "cost_per_success_usd": cost / 1000 / (score * 0.93) if cost else None,
            "total_cost_usd": (cost or 0) * 0.18, "per_task": per_task(score),
            "pass@1": p1, "pass@2": 1 - (1 - p1) ** 2, "pass@4": 1 - (1 - p1) ** 4,
            "pass^1": p1, "pass^2": p1 ** 2, "pass^4": p1 ** 4, "passk_problems": 60}


runs = []
for split, shift in [("test", 0), ("gold", -0.04), ("ood", -0.12)]:
    for mode, mname in MODES.items():
        for exp, base in [("E0", 0.31), ("E1", 0.55), ("E2", 0.66)]:
            b = base + shift + {"no_think": 0, "think": 0.04, "rag_agent": 0.02}[mode] + rng.uniform(-0.02, 0.02)
            lat = {"no_think": 7.5, "think": 21.0, "rag_agent": 8.4}[mode] * rng.uniform(0.9, 1.1)
            runs.append(run(f"{'base' if exp == 'E0' else 'qwen3-4b-es-immtax-sft-' + exp}@{mode}",
                            f"Qwen3-4B {exp} ({mname})", "student", f"Qwen3-4B · {mname}", exp, b, lat, None,
                            5.1 + (0.4 if mode == "think" else 0), {"think": 1900, "no_think": 620, "rag_agent": 650}[mode],
                            split, exp, mode))
    for model, disp, efforts in [("claude-haiku-5-5", "Haiku 5.5", {"low": (0.62, 0.21), "medium": (0.66, 0.29)}),
                                 ("claude-sonnet-5-5", "Sonnet 5.5", {"low": (0.76, 9.4), "medium": (0.80, 13.1)}),
                                 ("claude-opus-5-5", "Opus 5.5", {"medium": (0.84, 24.9)})]:
        for eff, (sc, cost) in efforts.items():
            runs.append(run(f"{model}@{eff}", f"{disp} ({eff})", "claude", disp, eff, sc + shift * 0.6,
                            rng.uniform(5, 16), cost, None, rng.randint(900, 2600), split))

training = []
for exp, n in [("E1", 760), ("E2", 3800)]:
    steps = int(n * 2 / 8)
    curve = []
    for s in range(10, steps + 1, 10):
        loss = 0.42 + 1.1 * (0.985 ** (s / (2 if exp == "E2" else 1))) + rng.uniform(-0.03, 0.03)
        row = {"step": s, "loss": loss, "max_reserved_gb": 9.8 + rng.uniform(-0.2, 0.3)}
        if s % 100 == 0:
            row["eval_loss"] = loss + 0.06
        curve.append(row)
    training.append({"run_id": f"{exp}-demo", "experiment": exp, "train_examples": n, "runtime_s": n * 4.4,
                     "vram": {"max_reserved_gb": 10.4}, "power": {"avg_power_w": 148.0}, "curve": curve})

general = []
for bench, base in [("ifeval", 0.81), ("mmlu_pro", 0.58), ("gsm8k", 0.88), ("mgsm_direct_es", 0.74),
                    ("global_mmlu_es", 0.61), ("gpqa_diamond_zeroshot", 0.39), ("legalbench:rule_qa", 0.52)]:
    general.append({"label": "base", "benchmark": bench, "value": base, "metric": "acc", "source": "measured"})
    general.append({"label": "qwen3-4b-es-immtax-sft-E2", "benchmark": bench, "value": base + rng.uniform(-0.03, 0.01),
                    "metric": "acc", "source": "measured"})

SRC = ("Artículo 74 bis. Definición.\n1. Se halla en situación de residencia por teletrabajo de carácter internacional "
       "el nacional de un tercer Estado, autorizado a permanecer en España para ejercer una actividad laboral o "
       "profesional a distancia para empresas radicadas fuera del territorio nacional, mediante el uso exclusivo de "
       "medios y sistemas informáticos, telemáticos y de telecomunicación.")
q = "ejercer una actividad laboral o profesional a distancia para empresas radicadas fuera del territorio nacional"
i = SRC.find(q)
examples = [{"task_id": "demo-1", "task_type": "statute_qa", "question": "¿Puedo pedir la residencia por teletrabajo si trabajo para una empresa de Singapur?",
             "scenario": "Mei, china, trabaja en remoto para una empresa con sede en Singapur.", "source_text": SRC,
             "law_id": "BOE-A-2013-10074", "success": True, "critical": [], "model": "Qwen3-4B E2 (no-think)",
             "prediction": {"answer": "Sí: la residencia por teletrabajo internacional cubre la actividad a distancia para empresas radicadas fuera de España (art. 74 bis Ley 14/2013), sujeta al resto de requisitos.",
                            "evidence": [{"quote": q, "start_char": i, "end_char": i + len(q)}],
                            "citations": [{"law_id": "BOE-A-2013-10074", "article": "Artículo 74 bis"}]},
             "reference": {"answer": "Sí, si trabaja a distancia para una empresa radicada fuera de España."}},
            {"task_id": "demo-2", "task_type": "issue_spotting_abstention", "question": "Vivo en Pamplona, ¿cuánto pago de IRPF trimestral?",
             "scenario": "Iker reside en Navarra y es autónomo.", "source_text": SRC, "law_id": "BOE-A-2013-10074",
             "success": False, "critical": ["regional_case_not_qualified"], "model": "Qwen3-4B E2 (no-think)",
             "prediction": {"answer": "Debe ingresar el 20 % del rendimiento neto en el Modelo 130.", "evidence": [], "citations": []},
             "reference": {"answer": "Navarra tiene régimen foral propio; la fuente estatal no permite responder. Consulte a un asesor."}}]

data = {"meta": {"generated_at": "SYNTHETIC DEMO", "synthetic": True, "git_commit": None, "as_of_date": "2026-11-28",
                 "dataset_hash": "demo", "dataset_counts": {"train": 3800, "validation": 470, "test": 480, "gold": 120, "ood": 160},
                 "benchmark": "ES-ImmTax (Spanish immigration + autónomo tax)",
                 "pricing_snapshot": {"source": "configs/cost_budget.yaml", "checked_on": "2026-11-28",
                                      "usd_per_million_tokens": {"claude-opus-5-5": {"input": 4.0, "output": 20.0},
                                                                 "claude-sonnet-5-5": {"input": 2.0, "output": 10.0},
                                                                 "claude-haiku-5-5": {"input": 0.1, "output": 0.5}}}},
        "runs": runs, "general": general,
        "reference": [{"model": "Example reported model", "benchmark": "mmlu_pro", "score": 0.70, "source": "SYNTHETIC — not a real number", "read_on": None}],
        "training": training, "examples": examples,
        "api_spend": {"total_usd": 41.7, "rows": [
            {"stage": "questions", "model": "claude-sonnet-5-5", "status": "ok", "n": 134, "input_tokens": 260000, "output_tokens": 210000, "cost_usd": 2.6},
            {"stage": "answers", "model": "claude-sonnet-5-5", "status": "ok", "n": 850, "input_tokens": 2300000, "output_tokens": 1150000, "cost_usd": 16.1},
            {"stage": "answers", "model": "claude-opus-5-5", "status": "ok", "n": 150, "input_tokens": 410000, "output_tokens": 330000, "cost_usd": 8.2},
            {"stage": "critique", "model": "claude-haiku-5-5", "status": "ok", "n": 1000, "input_tokens": 3600000, "output_tokens": 300000, "cost_usd": 0.5},
            {"stage": "eval", "model": "claude-sonnet-5-5", "status": "ok", "n": 400, "input_tokens": 1000000, "output_tokens": 500000, "cost_usd": 7.0},
            {"stage": "eval", "model": "claude-opus-5-5", "status": "ok", "n": 120, "input_tokens": 300000, "output_tokens": 180000, "cost_usd": 4.8}]},
        "economics": {"one_time_teacher_cost_usd": 27.4, "student_power_w": 148.0, "electricity_usd_per_kwh": None}}

out = Path(__file__).resolve().parents[1] / "fixtures" / "demo_dashboard_data.json"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(data, indent=1, ensure_ascii=False))
print("wrote", out, "(SYNTHETIC)")
