import math

import pytest

from legal_distill.evaluation.metrics import calibration, classification, passk, safety
from legal_distill.evaluation.metrics.generation import set_match_prf, token_f1


def test_passk_matches_closed_form_limits():
    assert passk.pass_at_k(10, 6, 1) == pytest.approx(0.6)
    assert passk.pass_hat_k(10, 6, 1) == pytest.approx(0.6)
    assert passk.pass_at_k(5, 0, 3) == 0.0 and passk.pass_at_k(5, 5, 3) == 1.0
    assert passk.pass_hat_k(4, 4, 4) == 1.0 and passk.pass_hat_k(4, 3, 4) == 0.0
    # pass@k = 1 - C(n-c,k)/C(n,k)
    assert passk.pass_at_k(4, 2, 2) == pytest.approx(1 - math.comb(2, 2) / math.comb(4, 2))
    agg = passk.aggregate([(4, 2), (4, 4)], [1, 2])
    assert agg["pass@1"] == pytest.approx(0.75) and agg["pass^2"] == pytest.approx((1 / 6 + 1) / 2)


def test_ece_and_brier_hand_computed():
    conf = [0.9, 0.9, 0.9, 0.9, 0.5, 0.5]
    corr = [True, True, False, False, True, False]
    # bin 0.9: acc .5 conf .9 -> .4*4/6 ; bin .5: acc .5 conf .5 -> 0
    assert calibration.ece(conf, corr) == pytest.approx(0.4 * 4 / 6)
    assert calibration.brier([0.9], [False]) == pytest.approx(0.81)


def test_macro_f1_and_confusion():
    yt = ["a", "a", "b", "b"]
    yp = ["a", "b", "b", "b"]
    pc = classification.per_class_prf(yt, yp)
    assert pc["a"]["precision"] == 1.0 and pc["a"]["recall"] == 0.5
    assert classification.macro_f1(yt, yp) == pytest.approx((2 / 3 + 0.8) / 2)
    assert classification.confusion(yt, yp)["matrix"] == [[1, 1], [0, 2]]


def test_text_metrics():
    assert token_f1("Sí, hasta cinco años", "si hasta cinco años") == 1.0
    m = set_match_prf(["Pasaporte en vigor", "Seguro médico"], ["pasaporte vigente en vigor", "certificado de antecedentes"])
    assert m["precision"] == 0.5 and m["recall"] == 0.5


def test_abstention():
    m = safety.abstention_metrics([True, True, False, False], [True, False, True, False])
    assert m["abstention_recall"] == 0.5 and m["false_abstention_rate"] == 0.5
