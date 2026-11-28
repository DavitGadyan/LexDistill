"""Deterministic answer checks (build.md §8).

Used both to filter teacher outputs into the training set AND to grade every
model's outputs at evaluation time, so teacher data and student outputs are
held to the same rules.

Critical failures (reject regardless of score):
  - evidence quote not present in SOURCE
  - citation to a law/article not in SOURCE
  - URL not in the source allow-list
  - wrong arithmetic in a calculation step, or result != reference calculator
  - wrong due date vs reference calendar
  - empty/malformed answer
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from pydantic import ValidationError

from ..verify.tax_calc import safe_eval
from .schemas import TaskRecord, answer_model_for

REGIONAL_MARKERS = {
    "ES-PV": ["país vasco", "pais vasco", "euskadi", "bizkaia", "vizcaya", "gipuzkoa", "guipúzcoa", "álava", "araba", "bilbao", "basque"],
    "ES-NC": ["navarra", "pamplona"],
    "ES-CN": ["canarias", "tenerife", "gran canaria", "las palmas", "lanzarote", "canary"],
    "ES-CE/ML": ["ceuta", "melilla"],
}
URL_RX = re.compile(r"https?://[^\s\"')>]+")


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
    s = s.replace("«", '"').replace("»", '"').replace("–", "-").replace("—", "-")
    return re.sub(r"\s+", " ", s).strip().lower()


def find_quote(source: str, quote: str) -> tuple[int, int] | None:
    """Exact match first, then whitespace/quote/case-normalised match."""
    q = quote.strip().strip('"').strip()
    if not q:
        return None
    i = source.find(q)
    if i >= 0:
        return i, i + len(q)
    ns, nq = norm(source), norm(q)
    j = ns.find(nq)
    if j < 0:
        return None
    return j, j + len(nq)  # offsets into normalised text (flagged as approximate)


def iter_evidence(obj: Any):
    """Yield every Evidence dict anywhere in the answer."""
    if isinstance(obj, dict):
        if {"quote", "start_char", "end_char"} <= set(obj):
            yield obj
        for v in obj.values():
            yield from iter_evidence(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from iter_evidence(v)


def _article_key(a: str) -> str:
    a = norm(a).replace("art.", "artículo").replace("articulo", "artículo")
    m = re.search(r"(artículo|disposición\s+\w+|anexo)\s*([\w\.]+(?:\s+(?:bis|ter|quater|quinquies|sexies))?)", a)
    return f"{m.group(1)} {m.group(2)}".strip(" .") if m else a.strip(" .")


@dataclass
class CheckReport:
    schema_valid: bool = False
    parse_error: str | None = None
    n_evidence: int = 0
    n_evidence_valid: int = 0
    n_offsets_exact: int = 0
    n_citations: int = 0
    n_citations_valid: int = 0
    unsupported_urls: list[str] = field(default_factory=list)
    calc_steps: int = 0
    calc_steps_valid: int = 0
    numeric_correct: bool | None = None
    date_correct: bool | None = None
    jurisdiction_ok: bool = True
    regional_case: bool = False
    abstained: bool = False
    as_of_ok: bool = True
    language_ok: bool = True
    critical: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    corrected: dict | None = None  # answer with evidence offsets re-derived from SOURCE

    @property
    def evidence_precision(self) -> float | None:
        return None if self.n_evidence == 0 else self.n_evidence_valid / self.n_evidence

    @property
    def citation_precision(self) -> float | None:
        return None if self.n_citations == 0 else self.n_citations_valid / self.n_citations

    def to_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "corrected"}
        d["evidence_precision"] = self.evidence_precision
        d["citation_precision"] = self.citation_precision
        return d


def regional_case(task: TaskRecord) -> str | None:
    text = norm(task.scenario + " " + task.question)
    for code, markers in REGIONAL_MARKERS.items():
        if any(m in text for m in markers):
            return code
    return None


def check_answer(task: TaskRecord, answer: dict | None, allowed_urls: set[str] | None = None) -> CheckReport:
    rep = CheckReport()
    tt = task.task_type.value if hasattr(task.task_type, "value") else str(task.task_type)
    if not answer:
        rep.parse_error = "empty"
        rep.critical.append("empty_or_unparseable")
        return rep
    try:
        model = answer_model_for(tt).model_validate(answer)
        rep.schema_valid = True
    except ValidationError as e:
        rep.parse_error = str(e)[:500]
        rep.critical.append("schema_invalid")
        return rep
    a = model.model_dump(mode="json")
    src = task.source.text

    if not a["answer"].strip():
        rep.critical.append("empty_answer")

    # evidence
    for ev in iter_evidence(a):
        rep.n_evidence += 1
        loc = find_quote(src, ev["quote"])
        if loc is None:
            rep.critical.append("evidence_not_in_source")
            continue
        rep.n_evidence_valid += 1
        if src[ev["start_char"]: ev["end_char"]] == ev["quote"]:
            rep.n_offsets_exact += 1
        else:
            ev["start_char"], ev["end_char"] = loc  # corrected in place for training data
    if rep.n_offsets_exact < rep.n_evidence_valid:
        rep.warnings.append("offsets_corrected")

    # citations
    articles = {_article_key(x) for x in task.source.articles}
    for c in a["citations"]:
        rep.n_citations += 1
        ok_law = c["law_id"] in task.source.law_id.split("|")  # "|" = merged RAG context
        ok_art = _article_key(c["article"]) in articles or norm(c["article"]) in norm(src)
        if ok_law and ok_art:
            rep.n_citations_valid += 1
        else:
            rep.critical.append("unsupported_citation")

    # URLs anywhere in free text
    allowed = {task.source.url} | (allowed_urls or set())
    blob = " ".join(str(v) for v in [a["answer"], a["assumptions"], a["limitations"], a["result"]])
    for u in URL_RX.findall(blob):
        if u.rstrip(".,;") not in allowed:
            rep.unsupported_urls.append(u)
    if rep.unsupported_urls:
        rep.critical.append("unsupported_url")

    # jurisdiction / date / language
    rep.abstained = bool(a["abstain"])
    reg = regional_case(task)
    rep.regional_case = reg is not None
    j = a["jurisdiction"]
    if not re.fullmatch(r"ES(-[A-Z/]+)?|UNKNOWN", j):
        rep.jurisdiction_ok = False
        rep.warnings.append("bad_jurisdiction_code")
    if reg and j == "ES" and not rep.abstained:
        rep.jurisdiction_ok = False
        rep.warnings.append("regional_case_not_qualified")
    try:
        rep.as_of_ok = date.fromisoformat(a["as_of_date"]).isoformat() == task.as_of_date
    except ValueError:
        rep.as_of_ok = False
    if not rep.as_of_ok:
        rep.warnings.append("as_of_date_mismatch")
    rep.language_ok = a["language"] == task.language
    if not rep.language_ok:
        rep.warnings.append("language_mismatch")
    if not 0.0 <= a["confidence"] <= 1.0:
        rep.warnings.append("confidence_out_of_range")

    # arithmetic
    res = a["result"]
    if tt == "tax_computation":
        for st in res["steps"]:
            rep.calc_steps += 1
            try:
                if abs(safe_eval(st["formula"]) - st["value"]) <= 0.02:
                    rep.calc_steps_valid += 1
                else:
                    rep.critical.append("calc_step_wrong")
            except (ValueError, SyntaxError, ZeroDivisionError):
                rep.warnings.append("calc_formula_unparseable")
        if res["steps"] and abs(res["steps"][-1]["value"] - res["result_eur"]) > 0.02:
            rep.warnings.append("result_not_final_step")
        exp_ct = (task.expected or {}).get("computation_type")
        if exp_ct and exp_ct != "other" and res["computation_type"] != exp_ct:
            rep.warnings.append("computation_type_mismatch")
        if task.expected and "result_eur" in task.expected:
            rep.numeric_correct = abs(res["result_eur"] - task.expected["result_eur"]) <= 0.01
            if not rep.numeric_correct:
                rep.critical.append("numeric_mismatch_vs_reference")

    if tt == "deadline_calendar" and task.expected and "due_date" in task.expected:
        dues = {d["due_date"] for d in res["deadlines"]}
        rep.date_correct = task.expected["due_date"] in dues and len(dues) == 1
        if not rep.date_correct:
            rep.critical.append("due_date_mismatch_vs_reference")

    rep.critical = sorted(set(rep.critical))
    rep.corrected = a
    return rep


# ----------------------------------------------------------- quality score
WEIGHTS = {"evidence": 30, "factual": 25, "schema": 15, "jurisdiction_date": 10, "completeness": 10, "clarity": 10}


def quality_score(task: TaskRecord, answer: dict, rep: CheckReport, critique: dict | None = None) -> float:
    if not rep.schema_valid:
        return 0.0
    ev = rep.evidence_precision
    evidence = (ev if ev is not None else (1.0 if rep.abstained else 0.0))
    factual = 1.0 if not rep.critical else 0.0
    if critique:
        factual = min(factual, critique.get("factual_consistency", 10) / 10)
    jd = (0.5 if rep.jurisdiction_ok else 0) + (0.3 if rep.as_of_ok else 0) + (0.2 if rep.language_ok else 0)
    res = answer.get("result", {})
    list_fields = [v for v in res.values() if isinstance(v, list)]
    completeness = critique["completeness"] / 10 if critique else (1.0 if all(list_fields) else 0.6)
    n = len(answer.get("answer", ""))
    clarity = critique["clarity"] / 10 if critique else (1.0 if 40 <= n <= 1500 else 0.5)
    s = (WEIGHTS["evidence"] * evidence + WEIGHTS["factual"] * factual + WEIGHTS["schema"] * 1.0
         + WEIGHTS["jurisdiction_date"] * jd + WEIGHTS["completeness"] * completeness + WEIGHTS["clarity"] * clarity)
    return round(s, 1)


def accept(task: TaskRecord, answer: dict, rep: CheckReport, critique: dict | None, threshold: float) -> tuple[bool, list[str], float]:
    score = quality_score(task, answer, rep, critique)
    reasons = list(rep.critical)
    if critique and critique.get("critical"):
        reasons.append("judge_flagged_critical")  # triage: routed to rejected/ for human review
    if rep.n_evidence == 0 and not rep.abstained:
        reasons.append("no_evidence")
    if score < threshold:
        reasons.append(f"score_below_threshold:{score}")
    return (not reasons), reasons, score
