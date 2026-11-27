from conftest import SOURCE, make_task, quote_ev

from legal_distill.data.validators import accept, check_answer, find_quote, quality_score


def test_good_answer_passes(task, good_answer):
    rep = check_answer(task, good_answer)
    assert rep.schema_valid and not rep.critical
    assert rep.evidence_precision == 1.0 and rep.citation_precision == 1.0
    ok, reasons, score = accept(task, rep.corrected, rep, None, 80)
    assert ok, reasons
    assert score >= 80


def test_fabricated_quote_is_critical(task, good_answer):
    good_answer["evidence"] = [{"quote": "El visado se concede automáticamente", "start_char": 0, "end_char": 10}]
    rep = check_answer(task, good_answer)
    assert "evidence_not_in_source" in rep.critical
    assert not accept(task, rep.corrected, rep, None, 80)[0]


def test_offsets_are_corrected(task, good_answer):
    good_answer["evidence"][0]["start_char"] = 0
    rep = check_answer(task, good_answer)
    assert not rep.critical and "offsets_corrected" in rep.warnings
    ev = rep.corrected["evidence"][0]
    assert SOURCE[ev["start_char"]: ev["end_char"]] == ev["quote"]


def test_whitespace_normalised_quote_found():
    assert find_quote(SOURCE, "ejercer  una actividad\nlaboral") is not None


def test_unsupported_citation(task, good_answer):
    good_answer["citations"].append({"law_id": "BOE-A-2000-544", "article": "Artículo 31"})
    assert "unsupported_citation" in check_answer(task, good_answer).critical


def test_unsupported_url(task, good_answer):
    good_answer["answer"] += " Ver https://example.com/visados"
    assert "unsupported_url" in check_answer(task, good_answer).critical


def test_regional_case_requires_qualification(source, good_answer):
    t = make_task(source, scenario="Ane vive en Bilbao (Bizkaia) y es autónoma.")
    rep = check_answer(t, good_answer)
    assert rep.regional_case and not rep.jurisdiction_ok
    good_answer["jurisdiction"] = "ES-PV"
    assert check_answer(t, good_answer).jurisdiction_ok


def test_tax_numeric_checks(source, good_answer):
    t = make_task(source, task_type="tax_computation", expected={"result_eur": 1700.0})
    a = dict(good_answer, task_type="tax_computation")
    a["result"] = {"kind": "tax_computation", "computation_type": "irpf_130_quarter", "result_label": "a ingresar",
                   "steps": [{"description": "20%", "formula": "0.20 * (30000 - 8000)", "value": 4400.0},
                             {"description": "menos", "formula": "4400 - 1500 - 1200", "value": 1700.0}],
                   "result_eur": 1700.0}
    a["evidence"] = [quote_ev(SOURCE, "el 20 por ciento del rendimiento neto")]
    a["citations"] = [{"law_id": "BOE-A-2013-10074", "article": "Artículo 110"}]
    rep = check_answer(t, a)
    assert rep.numeric_correct and not rep.critical and rep.calc_steps_valid == 2
    a["result"]["steps"][0]["value"] = 4000.0
    a["result"]["result_eur"] = 1300.0
    rep = check_answer(t, a)
    assert "calc_step_wrong" in rep.critical and "numeric_mismatch_vs_reference" in rep.critical


def test_empty_answer(task):
    assert "empty_or_unparseable" in check_answer(task, None).critical


def test_quality_score_bounds(task, good_answer):
    rep = check_answer(task, good_answer)
    assert 0 <= quality_score(task, rep.corrected, rep) <= 100
