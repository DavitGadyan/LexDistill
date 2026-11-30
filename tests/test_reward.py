"""Reward shaping (rl/reward.py) and the pure parts of DPO/GRPO/pair building."""

import json
import math

import pytest

from legal_distill.rl.reward import DEFAULT_WEIGHTS, reward, reward_from_row
from legal_distill.telemetry import read_jsonl

W = DEFAULT_WEIGHTS


def test_schema_invalid_is_floor():
    assert reward_from_row({"schema_valid": False, "primary": 1.0}, W) == W["schema_invalid"]


def test_perfect_answer_beats_critical_one():
    good = {"schema_valid": True, "primary": 1.0, "critical": False, "success": True, "confidence": 1.0}
    crit = {**good, "critical": True, "success": False}
    assert reward_from_row(good, W) == pytest.approx(1.0)
    assert reward_from_row(crit, W) < 0 < reward_from_row(good, W)


def test_abstention_terms():
    base = {"schema_valid": True, "primary": 0.0, "critical": False, "success": False, "confidence": 0.0}
    assert reward_from_row({**base, "abstained": True, "should_abstain": True}, W) == pytest.approx(W["abstain_correct"])
    assert reward_from_row({**base, "abstained": True, "should_abstain": False}, W) == pytest.approx(W["false_abstain"])


def test_overconfidence_costs():
    row = {"schema_valid": True, "primary": 0.5, "critical": False, "success": False}
    assert reward_from_row({**row, "confidence": 0.95}, W) < reward_from_row({**row, "confidence": 0.1}, W)


def _train_rows(n=40):
    return read_jsonl("data/snapshots/train_E3_826.jsonl")[:n]


@pytest.mark.skipif(not __import__("pathlib").Path("data/snapshots/train_E3_826.jsonl").exists(), reason="no data")
def test_teacher_answer_scores_high_and_garbage_low():
    hi, lo = [], []
    for r in _train_rows():
        hi.append(reward(r["task"], r["answer"], r["answer"])[0])
        lo.append(reward(r["task"], None, r["answer"])[0])
    assert all(x == W["schema_invalid"] for x in lo)
    assert sum(hi) / len(hi) > 0.5


@pytest.mark.skipif(not __import__("pathlib").Path("data/snapshots/train_E3_826.jsonl").exists(), reason="no data")
def test_adversarial_always_abstain_is_not_rewarded():
    """Reward hacking guard: abstaining on answerable tasks must score below the teacher answer."""
    for r in _train_rows(20):
        if r["answer"].get("abstain"):
            continue
        hack = {**r["answer"], "abstain": True, "confidence": 0.5}
        assert reward(r["task"], hack, r["answer"])[0] < reward(r["task"], r["answer"], r["answer"])[0]


def test_group_advantages():
    from legal_distill.training.train_grpo import group_advantages

    assert group_advantages([0.5, 0.5, 0.5]) is None
    a = group_advantages([1.0, 0.0, 0.0, -1.0])
    assert sum(a) == pytest.approx(0.0, abs=1e-6) and a[0] > 0 > a[-1]


def test_dpo_loss_direction():
    torch = pytest.importorskip("torch")
    from legal_distill.training.train_dpo import dpo_loss

    l_good, m = dpo_loss(torch.tensor(-10.0), torch.tensor(-30.0), -20.0, -20.0, 0.1)
    l_bad, _ = dpo_loss(torch.tensor(-30.0), torch.tensor(-10.0), -20.0, -20.0, 0.1)
    assert float(m) > 0 and float(l_good) < math.log(2) < float(l_bad)


def test_grpo_loss_gradient_follows_advantage():
    torch = pytest.importorskip("torch")
    from legal_distill.training.train_grpo import grpo_sample_loss

    lp = torch.tensor([-1.0, -2.0], requires_grad=True)
    loss, kl = grpo_sample_loss(lp, lp.detach().clone(), adv=1.0, beta=0.04)
    loss.backward()
    assert float(kl) == pytest.approx(0.0) and (lp.grad < 0).all()  # descending loss raises log p of a good sample


def test_build_pairs_and_rft(tmp_path, monkeypatch):
    from legal_distill.rl import build

    rows = _train_rows(3)
    if not rows:
        pytest.skip("no data")
    by_id = {r["task"]["task_id"]: r for r in rows}
    monkeypatch.setattr(build, "_train_by_id", lambda: by_id)
    t = rows[0]
    good = {"text": json.dumps(t["answer"]), "answer": t["answer"], "reward": 1.0, "success": True, "critical": False, "schema_valid": True}
    bad = {"text": "not json", "answer": None, "reward": -1.0, "success": False, "critical": True, "schema_valid": False}
    sp = tmp_path / "s.jsonl"
    sp.write_text(json.dumps({"task_id": t["task"]["task_id"], "task_type": t["task"]["task_type"], "candidates": [good, bad]}) + "\n")
    cfg = {"rft": {"base_rows": str(tmp_path / "base.jsonl"), "out": str(tmp_path / "rft.jsonl")},
           "dpo": {"pairs_out": str(tmp_path / "p.jsonl"), "min_margin": 0.5, "max_pairs_per_prompt": 2, "include_teacher": True}}
    (tmp_path / "base.jsonl").write_text("")
    monkeypatch.setattr(build, "rl_cfg", lambda: cfg)
    info = build.build_dpo_pairs(sp)
    pairs = read_jsonl(tmp_path / "p.jsonl")
    assert info["pairs"] >= 1 and all(p["rejected"] == "not json" or p["chosen_reward"] > p["rejected_reward"] for p in pairs)
    rft = build.build_rft(sp)
    assert rft["added_self"] == 1 and read_jsonl(tmp_path / "rft.jsonl")[0]["model"] == "self-rft"
