import pytest
from pydantic import ValidationError

from legal_distill.data.schemas import RESULT_MODELS, TASK_TYPES, answer_model_for, parse_answer


def test_every_task_has_result_model():
    assert set(TASK_TYPES) == set(RESULT_MODELS)


def test_valid_answer_parses(good_answer):
    a = answer_model_for("statute_qa").model_validate(good_answer)
    assert a.result.short_answer
    assert parse_answer(good_answer).result.kind == "statute_qa"


def test_extra_fields_rejected(good_answer):
    good_answer["chain_of_thought"] = "secret"
    with pytest.raises(ValidationError):
        answer_model_for("statute_qa").model_validate(good_answer)


def test_wrong_result_kind_rejected(good_answer):
    good_answer["result"] = {"kind": "tax_computation", "computation_type": "other", "steps": [], "result_eur": 1.0,
                             "result_label": "x"}
    with pytest.raises(ValidationError):
        answer_model_for("statute_qa").model_validate(good_answer)


def test_schema_has_no_discriminator_keyword():
    import json

    from anthropic.lib._parse._transform import transform_schema
    from pydantic import TypeAdapter

    for t in TASK_TYPES:
        s = json.dumps(transform_schema(TypeAdapter(answer_model_for(t)).json_schema()))
        assert "discriminator" not in s


def test_schema_hint_lists_enums_and_is_compact():
    from legal_distill.data.schemas import TASK_TYPES
    from legal_distill.training.format_dataset import schema_hint

    for t in TASK_TYPES:
        h = schema_hint(t)
        assert "document_interpretation|general_information|jurisdiction_specific_issue_spotting" in h
        assert f"kind: {t}" in h and len(h) < 2000
