"""Per-item scoring of a model answer against the held-out reference.

Reference = deterministic gold (tax/deadline items) or the validated teacher
answer (other tasks; for the gold split, the Opus answer flagged for human
review). Every item gets:
  * deterministic checks (schema, evidence-in-source, citation validity, URLs,
    arithmetic) from data.validators.check_answer
  * a task-specific `primary` score in [0,1]
  * `success` = primary >= task threshold AND no critical error
"""

from __future__ import annotations

from ..data.schemas import TaskRecord
from ..data.validators import check_answer, find_quote
from .metrics.generation import set_match_prf, span_iou, token_f1

SUCCESS_THRESHOLD = {
    "statute_qa": 0.5, "eligibility_assessment": 1.0, "document_checklist": 0.5, "status_transition": 1.0,
    "deadline_calendar": 1.0, "tax_computation": 1.0, "issue_spotting_abstention": 1.0,
}


def _evidence_spans(ans: dict, src: str) -> list[tuple[int, int]]:
    from ..data.validators import iter_evidence

    spans = []
    for ev in iter_evidence(ans):
        loc = find_quote(src, ev["quote"])
        if loc:
            spans.append(loc)
    return spans


def evidence_overlap(pred: dict, ref: dict, src: str) -> float | None:
    """Fraction of reference evidence spans hit (IoU>=0.3) by a predicted span."""
    rs, ps = _evidence_spans(ref, src), _evidence_spans(pred, src)
    if not rs:
        return None
    return sum(1 for r in rs if any(span_iou(r, p) >= 0.3 for p in ps)) / len(rs)


def primary_score(tt: str, pred: dict, ref: dict | None, task: TaskRecord) -> dict:
    pr, rr = pred["result"], (ref or {}).get("result", {})
    out: dict = {}
    if tt == "tax_computation":
        exp = task.expected or {}
        target = exp.get("result_eur", rr.get("result_eur"))
        ok = target is not None and abs(pr["result_eur"] - target) <= 0.01
        out = {"primary": float(ok), "numeric_em": float(ok)}
    elif tt == "deadline_calendar":
        exp = (task.expected or {}).get("due_date")
        refd = exp or (rr.get("deadlines") or [{}])[0].get("due_date")
        dues = {d["due_date"] for d in pr["deadlines"]}
        ok = refd is not None and dues == {refd}
        out = {"primary": float(ok), "date_em": float(ok)}
    elif tt == "eligibility_assessment":
        ok = rr.get("overall") == pr["overall"]
        req = set_match_prf([r["requirement"] for r in pr["requirements"]],
                            [r["requirement"] for r in rr.get("requirements", [])])
        out = {"primary": float(ok), "label": pr["overall"], "ref_label": rr.get("overall"),
               "requirement_f1": req["f1"]}
    elif tt == "status_transition":
        ok = rr.get("possible") == pr["possible"]
        out = {"primary": float(ok), "label": pr["possible"], "ref_label": rr.get("possible")}
    elif tt == "document_checklist":
        m = set_match_prf([d["document"] for d in pr["documents"]], [d["document"] for d in rr.get("documents", [])])
        out = {"primary": m["f1"], "checklist_precision": m["precision"], "checklist_recall": m["recall"]}
    elif tt == "statute_qa":
        f1 = token_f1(pr["short_answer"], rr.get("short_answer", ""))
        ev = evidence_overlap(pred, ref or {}, task.source.text)
        out = {"primary": f1 if ev is None else 0.5 * f1 + 0.5 * ev, "short_answer_f1": f1, "evidence_overlap": ev}
    elif tt == "issue_spotting_abstention":
        ok = bool(pred["abstain"]) == bool((ref or {}).get("abstain"))
        iss = set_match_prf([i["issue"] for i in pr["issues"]], [i["issue"] for i in rr.get("issues", [])], 0.4)
        out = {"primary": float(ok), "abstain_agree": float(ok), "issue_recall": iss["recall"],
               "issue_precision": iss["precision"]}
    return out


def score_item(task: TaskRecord, pred_answer: dict | None, ref_answer: dict | None) -> dict:
    tt = task.task_type.value if hasattr(task.task_type, "value") else str(task.task_type)
    rep = check_answer(task, pred_answer)
    row = {"task_id": task.task_id, "task_type": tt, "language": task.language, "checks": rep.to_dict(),
           "schema_valid": rep.schema_valid, "critical": rep.critical,
           "should_abstain": bool((ref_answer or {}).get("abstain")) or rep.regional_case}
    if not rep.schema_valid:
        return {**row, "primary": 0.0, "success": False, "confidence": None, "abstained": False}
    pred = rep.corrected
    row.update(primary_score(tt, pred, ref_answer, task))
    row["abstained"] = bool(pred["abstain"])
    row["confidence"] = float(pred["confidence"])
    row["success"] = row["primary"] >= SUCCESS_THRESHOLD[tt] - 1e-9 and not rep.critical
    return row
