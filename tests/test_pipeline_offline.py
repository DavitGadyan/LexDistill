"""End-to-end without any API: deterministic tasks -> mock teacher answers built
from the reference calculators -> validate -> split -> score -> report."""

import json

import pytest

from legal_distill.config import dataset_cfg
from legal_distill.data.builder import deterministic_tasks, load_chunks
from legal_distill.data.validators import find_quote


def mock_teacher(task, wrong=False):
    tt = task.task_type.value
    src = task.source.text
    if tt == "tax_computation":
        val = task.expected["result_eur"] + (5.0 if wrong else 0.0)
        result = {"kind": "tax_computation", "computation_type": task.expected["computation_type"],
                  "steps": [{"description": "resultado", "formula": f"{val:.2f}", "value": round(val, 2)}],
                  "result_eur": round(val, 2), "result_label": task.expected["result_label"]}
        quote = "21 por ciento" if "21 por ciento" in src else ("20 por ciento" if "20 por ciento" in src else "15 por ciento")
    else:
        result = {"kind": "deadline_calendar", "deadlines": [{"obligation": "IVA/IRPF", "form": "Modelo 303",
                  "period": task.expected["period"], "due_date": task.expected["due_date"], "rule": "plazo trimestral",
                  "evidence": []}]}
        quote = "se entenderá prorrogado al primer día hábil siguiente"
    i, j = find_quote(src, quote)
    return {"task_type": tt, "jurisdiction": "ES", "as_of_date": task.as_of_date, "language": task.language,
            "legal_scope": "general_information", "answer": "Resultado calculado según la norma citada en la fuente.",
            "result": result, "evidence": [{"quote": quote, "start_char": i, "end_char": j}],
            "citations": [{"law_id": task.source.law_id, "article": task.source.articles[0]}],
            "assumptions": [], "limitations": ["Información general."], "abstain": False, "confidence": 0.8,
            "needs_lawyer_review": False}


@pytest.fixture
def tmp_paths(tmp_path, monkeypatch):
    ds = dataset_cfg()
    paths = dict(ds["paths"])
    for k in ["tasks", "raw", "accepted", "rejected", "train", "validation", "test", "gold", "ood"]:
        paths[k] = str(tmp_path / f"{k}.jsonl")
    monkeypatch.setitem(ds, "paths", {**paths, "db": str(tmp_path / "db.sqlite")})
    return tmp_path


def test_offline_pipeline(tmp_paths):
    chunks = load_chunks()
    if not chunks:
        pytest.skip("corpus not built (run `lexdistill corpus`)")
    from legal_distill.data.pipeline import prepare_data, validate
    from legal_distill.evaluation.run_eval import summarize

    ds = dataset_cfg()
    tasks = deterministic_tasks(80, seed=1, chunks=chunks)
    with open(ds["paths"]["tasks"], "w") as f:
        for t in tasks:
            f.write(json.dumps(t.model_dump(mode="json"), ensure_ascii=False) + "\n")
    with open(ds["paths"]["raw"], "w") as f:
        for i, t in enumerate(tasks):
            f.write(json.dumps({"task_id": t.task_id, "model": "claude-opus-5-5" if i % 4 == 0 else "claude-sonnet-5-5",
                                "answer": mock_teacher(t, wrong=(i % 10 == 0))}, ensure_ascii=False) + "\n")
    summ = validate()
    assert summ["raw"] == 80
    # every 10th mock answer has a wrong number and must be rejected
    assert summ["rejection_reasons"].get("numeric_mismatch_vs_reference", 0) >= 4
    man = prepare_data()
    assert man["leakage"]["train_test_overlap"] == 0
    test_rows = [json.loads(l) for l in open(ds["paths"]["test"])]
    assert test_rows
    # a "model" that copies the reference scores 100%; a broken one scores 0 with schema errors
    preds_ok = [{"task_id": r["task"]["task_id"], "answer": r["answer"], "latency_s": 1.0, "output_tokens": 100}
                for r in test_rows]
    m = summarize("oracle@no_think", "test", test_rows, preds_ok, "base", "no_think")
    assert m["score"] == pytest.approx(1.0) and m["schema_validity"] == 1.0 and m["critical_error_rate"] == 0
    preds_bad = [{"task_id": r["task"]["task_id"], "answer": None, "latency_s": 1.0} for r in test_rows]
    m2 = summarize("broken@no_think", "test", test_rows, preds_bad, "base", "no_think")
    assert m2["score"] == 0 and m2["schema_validity"] == 0
