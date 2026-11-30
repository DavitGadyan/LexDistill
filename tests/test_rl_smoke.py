"""End-to-end CPU smoke test of the DPO and GRPO loops on a tiny random Qwen3 + LoRA adapter.

Runs without a GPU (no 4-bit) so it can be checked while the GPU is busy. Needs the Qwen3 tokenizer
in the local HF cache; skipped otherwise.
"""

import json
import os

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")


@pytest.fixture(scope="module")
def tiny_adapter(tmp_path_factory):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

    try:
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
    except Exception:
        pytest.skip("Qwen3 tokenizer not cached")
    d = tmp_path_factory.mktemp("tiny")
    cfg = Qwen3Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=8192,
                      tie_word_embeddings=True)
    torch.manual_seed(0)
    base = Qwen3ForCausalLM(cfg)
    base.save_pretrained(d / "base")
    m = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
    m.save_pretrained(d / "adapter")
    tok.save_pretrained(d / "adapter")
    (d / "adapter" / "lexdistill_meta.json").write_text(json.dumps({"base_model_id": str(d / "base")}))
    return d


def _rows(n):
    from legal_distill.telemetry import read_jsonl

    rows = read_jsonl("data/snapshots/train_E3_826.jsonl")[:n]
    if not rows:
        pytest.skip("no data")
    return rows


def test_dpo_loop(tiny_adapter, monkeypatch):
    from legal_distill.rl import common
    from legal_distill.training import train_dpo as td

    rows = _rows(4)
    pairs = [{"task_id": r["task"]["task_id"], "task": r["task"], "chosen": json.dumps(r["answer"], ensure_ascii=False),
              "rejected": "{}", "chosen_reward": 1.0, "rejected_reward": -1.0, "chosen_src": "teacher"} for r in rows]
    pp = tiny_adapter / "pairs.jsonl"
    pp.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs))
    monkeypatch.setattr(td, "rl_cfg", lambda: {"dpo": {"beta": 0.1, "learning_rate": 1e-3, "epochs": 1, "grad_accum": 2,
                                                       "warmup_ratio": 0.0, "max_seq_length": 8192, "val_fraction": 0.25, "seed": 0}})
    monkeypatch.setattr(common, "repo_path", lambda p: tiny_adapter / p)
    meta = td.train_dpo(str(tiny_adapter / "adapter"), str(pp), "E5", str(tiny_adapter / "out_dpo"))
    assert meta["steps"] == 1 and (tiny_adapter / "out_dpo" / "adapter_model.safetensors").exists()
    log = [json.loads(l) for l in open(tiny_adapter / "experiments" / meta["run_id"] / "trainer_log.jsonl")]
    assert any("loss" in r for r in log)


def test_grpo_loop(tiny_adapter, monkeypatch):
    import random

    from legal_distill.rl import common
    from legal_distill.training import train_grpo as tg

    rows = _rows(6)
    monkeypatch.setattr(tg, "rl_cfg", lambda: {"grpo": {"group_size": 3, "prompts_per_step": 1, "steps": 2, "beta_kl": 0.04,
                                                        "learning_rate": 1e-3, "temperature": 1.0, "top_p": 1.0,
                                                        "max_new_tokens": 8, "max_prompt_tokens": 8192, "warmup_steps": 0,
                                                        "save_every": 1, "task_mix": {}, "seed": 0}})
    monkeypatch.setattr(tg, "prompt_stream", lambda cfg, n: rows * 4)
    rng = random.Random(0)
    monkeypatch.setattr(tg, "reward", lambda task, ans, ref: (rng.random(), {"success": False}))  # random spread
    monkeypatch.setattr(common, "repo_path", lambda p: tiny_adapter / p)
    meta = tg.train_grpo(str(tiny_adapter / "adapter"), "E6", str(tiny_adapter / "out_grpo"))
    assert (tiny_adapter / "out_grpo" / "adapter_model.safetensors").exists()
    assert (tiny_adapter / "out_grpo" / "checkpoint-1" / "adapter_model.safetensors").exists()
    log = [json.loads(l) for l in open(tiny_adapter / "experiments" / meta["run_id"] / "trainer_log.jsonl")]
    assert all(r.get("loss") is not None and r["kl"] >= 0 for r in log)
    # the frozen reference must not have moved, the policy must have
    from safetensors.torch import load_file

    a0 = load_file(tiny_adapter / "adapter" / "adapter_model.safetensors")
    a1 = load_file(tiny_adapter / "out_grpo" / "adapter_model.safetensors")
    assert any(not torch.equal(a0[k], a1[k]) for k in a0 if "lora_B" in k)


def test_sample_loop(tiny_adapter, monkeypatch):
    from legal_distill.rl import sample as sm

    rows = _rows(2)
    monkeypatch.setattr(sm, "rl_cfg", lambda: {"sample": {"k": 2, "temperature": 1.0, "top_p": 1.0, "max_new_tokens": 8,
                                                          "max_prompts": 2}})
    monkeypatch.setattr(sm, "candidate_prompts", lambda cfg: rows)
    out = sm.sample(str(tiny_adapter / "adapter"), tiny_adapter / "samples.jsonl")
    recs = [json.loads(l) for l in open(out)]
    assert len(recs) == 2 and all(len(r["candidates"]) == 2 for r in recs)
    assert all(c["reward"] == -1.0 for r in recs for c in r["candidates"])  # random model -> unparseable
    sm.sample(str(tiny_adapter / "adapter"), tiny_adapter / "samples.jsonl")  # resume: nothing new
    assert len(open(out).readlines()) == 2
