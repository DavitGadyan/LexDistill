"""Scalar reward for one student answer, built on the evaluation scorer (evaluation/scoring.py).

The same function drives every stage (RFT selection, DPO pair ranking, GRPO advantages), so a model
can only gain reward by doing better on exactly what the benchmark measures: schema validity,
task score, no critical errors (code-checked amounts/dates, verbatim evidence, supported citations),
correct abstention and calibrated confidence.
"""

from __future__ import annotations

from functools import lru_cache

from ..config import repo_path
from ..data.schemas import TaskRecord
from ..evaluation.scoring import score_item

DEFAULT_WEIGHTS = {"schema_invalid": -1.0, "primary": 1.0, "critical": -1.0, "abstain_correct": 0.3,
                   "false_abstain": -0.5, "brier": -0.2}


@lru_cache(maxsize=1)
def rl_cfg() -> dict:
    import yaml

    return yaml.safe_load(repo_path("configs/rl.yaml").read_text())


def weights() -> dict:
    try:
        return {**DEFAULT_WEIGHTS, **(rl_cfg().get("reward") or {})}
    except FileNotFoundError:
        return dict(DEFAULT_WEIGHTS)


def reward_from_row(row: dict, w: dict | None = None) -> float:
    """Reward from a score_item() row."""
    w = w or weights()
    if not row.get("schema_valid"):
        return w["schema_invalid"]
    r = w["primary"] * float(row.get("primary") or 0.0)
    if row.get("critical"):
        r += w["critical"]
    abstained, should = bool(row.get("abstained")), bool(row.get("should_abstain"))
    if abstained and should:
        r += w["abstain_correct"]
    elif abstained and not should:
        r += w["false_abstain"]
    conf = row.get("confidence")
    if conf is not None:
        r += w["brier"] * (float(conf) - float(bool(row.get("success")))) ** 2
    return r


def reward(task: TaskRecord | dict, answer: dict | None, ref_answer: dict | None, w: dict | None = None) -> tuple[float, dict]:
    """(reward, score_item row). `answer` None = unparseable output."""
    if isinstance(task, dict):
        task = TaskRecord(**task)
    try:
        row = score_item(task, answer, ref_answer)
    except Exception as e:  # a malformed answer must never crash a training loop
        row = {"schema_valid": False, "critical": True, "primary": 0.0, "success": False, "error": str(e)[:200]}
    return reward_from_row(row, w), row
