"""Oracle (code-written) answers for the deterministic templates + RETA table cross-check against the BOE chunk text."""

import pytest

from legal_distill.data.builder import (NEW_FAMILIES, deterministic_tasks, load_chunks, parse_reta_block, reta_source)
from legal_distill.data.schemas import LegalAnswer
from legal_distill.data.validators import accept, check_answer
from legal_distill.evaluation.scoring import score_item
from legal_distill.teacher.oracle import SUPPORTED, oracle_answer
from legal_distill.verify import tax_calc as T


@pytest.fixture(scope="module")
def tasks():
    chunks = load_chunks()
    return deterministic_tasks(300, seed=7, chunks=chunks, mix="new") + deterministic_tasks(40, seed=1, chunks=chunks)


def test_all_templates_covered(tasks):
    assert {t.template_family for t in tasks} == SUPPORTED


def test_oracle_answers_validate_and_score(tasks):
    for t in tasks:
        ans = oracle_answer(t)
        LegalAnswer.model_validate(ans)
        rep = check_answer(t, ans)
        assert rep.schema_valid and not rep.critical and not rep.warnings, (t.template_family, rep.critical, rep.warnings)
        assert rep.n_evidence >= 1 and rep.n_offsets_exact == rep.n_evidence  # offsets are exact
        assert rep.calc_steps_valid == rep.calc_steps
        ok, reasons, score = accept(t, rep.corrected, rep, None, 80)
        assert ok, (t.template_family, reasons)
        s = score_item(t, ans, None)
        assert s["success"] and s["primary"] == 1.0
        assert ans["language"] == t.language and ans["abstain"] is False and ans["needs_lawyer_review"] is False


def test_wrong_number_is_rejected(tasks):
    t = next(t for t in tasks if t.template_family == "reta_cuota")
    ans = oracle_answer(t)
    ans["result"]["result_eur"] += 1.0
    assert "numeric_mismatch_vs_reference" in check_answer(t, ans).critical


def test_new_ids_do_not_collide():
    a = deterministic_tasks(200, seed=3, mix="new", start_idx=0)
    b = deterministic_tasks(200, seed=3, mix="new", start_idx=200)
    legacy = deterministic_tasks(50, seed=42)
    ids = [t.task_id for t in a + b + legacy]
    assert len(ids) == len(set(ids))


def test_mix_weights_favour_new_topics():
    ts = deterministic_tasks(1000, seed=5, mix="new")
    fam = {f: sum(1 for t in ts if t.template_family == f) for f in NEW_FAMILIES}
    assert fam["reta_cuota"] == 420 and fam["beckham_tax"] == 290


def test_reta_params_match_boe_text():
    """Every row of configs/es_tax_params.yaml reta.years equals the number printed in BOE-A-2022-12482 DT 1ª."""
    chunks = load_chunks()
    for year in (2023, 2024, 2025):
        src = reta_source(chunks, year)
        assert src is not None and len(src.text) <= 9000
        parsed = {(r["table"], r["tramo"]): r for r in parse_reta_block(src.text)}
        yaml_rows = T.params()["reta"]["years"][year]["tramos"]
        assert len(parsed) == len(yaml_rows) == 15
        for table, tramo, _upper, bmin, bmax in yaml_rows:
            assert (parsed[(table, tramo)]["base_min"], parsed[(table, tramo)]["base_max"]) == (bmin, bmax), (year, table, tramo)


def test_beckham_scale_in_source():
    t = next(t for t in deterministic_tasks(40, seed=2, mix="new") if t.template_family == "beckham_tax")
    assert "Hasta 600.000 euros.\n24\nDesde 600.000,01 euros en adelante.\n47" in t.source.text
