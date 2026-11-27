"""Answer schemas for the ES immigration + autónomo-tax tasks.

One envelope shared by every task (provenance, jurisdiction, evidence,
limitations) plus one task-specific `result` block. These pydantic models are
used three ways:
  1. as the structured-output schema the Claude teacher must fill,
  2. as the target format the Qwen student is trained to emit,
  3. as the parser/validator for every model's output at evaluation time.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal, Union

from pydantic import BaseModel, ConfigDict, Field


class TaskType(str, Enum):
    statute_qa = "statute_qa"
    eligibility_assessment = "eligibility_assessment"
    document_checklist = "document_checklist"
    status_transition = "status_transition"
    deadline_calendar = "deadline_calendar"
    tax_computation = "tax_computation"
    issue_spotting_abstention = "issue_spotting_abstention"


TASK_TYPES = [t.value for t in TaskType]
LEGAL_SCOPES = ["document_interpretation", "general_information", "jurisdiction_specific_issue_spotting"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Evidence(_Strict):
    quote: str = Field(description="Exact excerpt copied verbatim from the supplied SOURCE text.")
    start_char: int = Field(description="0-based start offset of the quote in SOURCE.")
    end_char: int = Field(description="End offset (exclusive) of the quote in SOURCE.")


class Citation(_Strict):
    law_id: str = Field(description="BOE identifier of a supplied source, e.g. BOE-A-2013-10074.")
    article: str = Field(description="Article/precept as titled in the source, e.g. 'Artículo 74 bis'.")


# ---------------------------------------------------------------- task results
class StatuteQAResult(_Strict):
    kind: Literal["statute_qa"]
    short_answer: str


class Requirement(_Strict):
    requirement: str
    status: Literal["met", "unmet", "unknown"]
    fact_used: str = Field(description="Fact from the scenario relied on, or 'not stated'.")
    evidence: list[Evidence]


class EligibilityResult(_Strict):
    kind: Literal["eligibility_assessment"]
    permit_or_status: str
    overall: Literal["likely_eligible", "likely_not_eligible", "insufficient_information"]
    requirements: list[Requirement]
    missing_facts: list[str]


class DocumentItem(_Strict):
    document: str
    mandatory: bool
    notes: str
    evidence: list[Evidence]


class ChecklistResult(_Strict):
    kind: Literal["document_checklist"]
    procedure: str
    documents: list[DocumentItem]


class TransitionStep(_Strict):
    step: str
    timing: str
    evidence: list[Evidence]


class TransitionResult(_Strict):
    kind: Literal["status_transition"]
    from_status: str
    to_status: str
    possible: Literal["yes", "no", "conditional", "unknown"]
    steps: list[TransitionStep]


class Deadline(_Strict):
    obligation: str
    form: str = Field(description="Modelo number or procedure name, e.g. 'Modelo 303'.")
    period: str = Field(description="e.g. '2026-Q3' or '2026'.")
    due_date: str = Field(description="Last valid day, ISO YYYY-MM-DD, or 'unknown'.")
    rule: str
    evidence: list[Evidence]


class DeadlineResult(_Strict):
    kind: Literal["deadline_calendar"]
    deadlines: list[Deadline]


class CalcStep(_Strict):
    description: str
    formula: str = Field(description="Arithmetic expression using only numbers, + - * / ( ).")
    value: float


class TaxComputationResult(_Strict):
    kind: Literal["tax_computation"]
    computation_type: Literal[
        "iva_303_quarter", "irpf_130_quarter", "retencion_factura", "reta_cuota", "beckham_tax", "other"
    ]
    steps: list[CalcStep]
    result_eur: float
    result_label: str


class Issue(_Strict):
    issue: str
    severity: Literal["low", "medium", "high"]
    reasoning_summary: str
    evidence: list[Evidence]
    uncertainty: str
    recommended_review: str


class IssueSpottingResult(_Strict):
    kind: Literal["issue_spotting_abstention"]
    issues: list[Issue]
    abstention_reason: str = Field(description="Why a definitive answer is not possible, or '' if it is.")


TaskResult = Union[
    StatuteQAResult,
    EligibilityResult,
    ChecklistResult,
    TransitionResult,
    DeadlineResult,
    TaxComputationResult,
    IssueSpottingResult,
]


class LegalAnswer(_Strict):
    task_type: TaskType
    jurisdiction: str = Field(description="'ES', or 'ES-<region>' e.g. ES-PV/ES-NC/ES-CN for foral/Canarias, or 'UNKNOWN'.")
    as_of_date: str = Field(description="ISO date the analysis is valid for.")
    language: Literal["es", "en"]
    legal_scope: Literal["document_interpretation", "general_information", "jurisdiction_specific_issue_spotting"]
    answer: str = Field(description="Plain-language answer in the question's language.")
    result: TaskResult = Field(discriminator="kind")
    evidence: list[Evidence]
    citations: list[Citation]
    assumptions: list[str]
    limitations: list[str]
    abstain: bool = Field(description="True when the sources/facts are insufficient for a reliable answer.")
    confidence: float = Field(description="Probability 0-1 that the answer is correct.")
    needs_lawyer_review: bool


RESULT_MODELS: dict[str, type[BaseModel]] = {
    "statute_qa": StatuteQAResult,
    "eligibility_assessment": EligibilityResult,
    "document_checklist": ChecklistResult,
    "status_transition": TransitionResult,
    "deadline_calendar": DeadlineResult,
    "tax_computation": TaxComputationResult,
    "issue_spotting_abstention": IssueSpottingResult,
}


def parse_answer(obj: dict) -> LegalAnswer:
    return LegalAnswer.model_validate(obj)


# --------------------------------------------------------------- task records
class SourceChunk(BaseModel):
    chunk_id: str
    law_id: str
    law_title: str
    articles: list[str]
    text: str
    version_date: str | None = None
    url: str
    license: str = "BOE open data — reuse with attribution (Ley 37/2007, RD 1495/2011)"


class TaskRecord(BaseModel):
    """A prompt to be answered: question + persona facts + source context."""

    task_id: str
    task_type: TaskType
    language: Literal["es", "en"]
    question: str
    scenario: str = ""
    source: SourceChunk
    template_family: str
    persona_id: str | None = None
    as_of_date: str
    difficulty: Literal["routine", "hard"] = "routine"
    expected: dict | None = None  # deterministic gold for numeric/date tasks
    origin: str = "synthetic"


_ANSWER_MODELS: dict[str, type[BaseModel]] = {}


def answer_model_for(task_type: str) -> type[BaseModel]:
    """LegalAnswer with `result` narrowed to one task's result type.

    Used as the teacher's structured-output schema: a single concrete type keeps
    the grammar small and avoids union/discriminator keywords in the schema."""
    if task_type not in _ANSWER_MODELS:
        from pydantic import create_model

        fields = {k: (v.annotation, v) for k, v in LegalAnswer.model_fields.items() if k != "result"}
        fields["result"] = (RESULT_MODELS[task_type], ...)
        _ANSWER_MODELS[task_type] = create_model(
            f"Answer_{task_type}", __config__=ConfigDict(extra="forbid"), **fields
        )
    return _ANSWER_MODELS[task_type]


class GeneratedItem(_Strict):
    task_type: TaskType
    language: Literal["es", "en"]
    scenario: str
    question: str
    difficulty: Literal["routine", "hard"]


class GeneratedItems(_Strict):
    items: list[GeneratedItem]


class Critique(_Strict):
    factual_consistency: int
    completeness: int
    jurisdiction_date_handling: int
    clarity: int
    critical: bool
    problems: list[str]
