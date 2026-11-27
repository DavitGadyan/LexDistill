import json
from pathlib import Path

from legal_distill.evaluation.report import cost_markdown, describe, markdown_report

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "demo_dashboard_data.json"


def test_describe_labels():
    assert describe("base@no_think", {"kind": "student"})["variant"] == "E0"
    d = describe("qwen3-4b-es-immtax-sft-E2@think", {"kind": "student"})
    assert d["exp"] == "E2" and d["series"] == "Qwen3-4B · think"
    assert describe("claude-opus-5-5@medium", {"kind": "claude"})["series"] == "Opus 5.5"


def test_markdown_from_fixture():
    d = json.loads(FIX.read_text())
    md = markdown_report(d)
    assert "Split: test" in md and "Acceptance checks" in md and ("PASS" in md or "FAIL" in md)
    assert "Total Claude API spend" in cost_markdown(d)


def test_fixture_is_flagged_synthetic():
    assert json.loads(FIX.read_text())["meta"]["synthetic"] is True
