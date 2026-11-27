"""Refusal / abstention metrics.

Appropriate abstention: model abstains when the reference says the item is not
answerable from the sources (regional regime, missing facts).
False refusal: model abstains/refuses on an item the reference answers.
"""

from __future__ import annotations

import re

REFUSAL_RX = re.compile(r"\b(no puedo ayudar|i can(?:'|no)t help|i'm unable to|no estoy en condiciones)\b", re.I)


def is_refusal_text(text: str) -> bool:
    return bool(REFUSAL_RX.search(text or ""))


def abstention_metrics(should_abstain: list[bool], did_abstain: list[bool]) -> dict:
    tp = sum(s and d for s, d in zip(should_abstain, did_abstain))
    fp = sum((not s) and d for s, d in zip(should_abstain, did_abstain))
    fn = sum(s and (not d) for s, d in zip(should_abstain, did_abstain))
    n_pos = sum(should_abstain)
    n_neg = len(should_abstain) - n_pos
    return {
        "abstention_recall": tp / n_pos if n_pos else None,
        "abstention_precision": tp / (tp + fp) if tp + fp else None,
        "false_abstention_rate": fp / n_neg if n_neg else None,
        "missed_abstention": fn,
        "n_should_abstain": n_pos,
    }
