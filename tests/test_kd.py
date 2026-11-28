"""Sparse top-k KD: alpha=0 reduces to the completion-only CE; the collator expands the sparse cache in place."""
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


def _tiny():
    torch.manual_seed(0)
    cfg = transformers.Qwen3Config(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, head_dim=8)
    return transformers.Qwen3ForCausalLM(cfg).eval()


def _batch(m, k=5):
    from legal_distill.training.format_dataset import PadCollator

    exs = []
    for n_prompt, L in ((12, 20), (15, 18)):
        ids = torch.randint(0, 97, (L,)).tolist()
        e = {"input_ids": ids, "attention_mask": [1] * L, "labels": [-100] * n_prompt + ids[n_prompt:]}
        with torch.no_grad():  # teacher = the model itself, sparse cache for answer positions only
            lp = torch.log_softmax(m(input_ids=torch.tensor([ids])).logits[0].float(), -1)
        v, i = lp[n_prompt - 1: L - 1].topk(k, -1)
        e.update(kd_start=n_prompt - 1, kd_ids=i.to(torch.int32), kd_lp=v.to(torch.float16))
        exs.append(e)
    return PadCollator(0)(exs)


def test_kd_alpha0_equals_ce_and_self_kl_small():
    from legal_distill.training.kd import kd_completion_loss
    from legal_distill.training.train_sft import completion_only_loss

    m = _tiny()
    b = _batch(m)
    t_ids, t_lp = b.pop("teacher_topk_ids"), b.pop("teacher_topk_logprobs")
    assert t_ids.shape[:2] == b["input_ids"].shape and (t_lp[0, :11] == -1e4).all()
    ce = completion_only_loss(m, b)
    assert torch.allclose(kd_completion_loss(m, b, t_ids, t_lp, 2.0, 0.0), ce, atol=1e-5)
    # student == teacher at T=1: KL(renormalised top-k || student) = -log(top-k mass), averaged over answer tokens
    kl_only = kd_completion_loss(m, b, t_ids, t_lp, 1.0, 1.0)
    mask = b["labels"][:, 1:] != -100
    mass = t_lp[:, :-1].float().exp().sum(-1)
    ref = (-mass.log())[mask].mean()
    assert torch.allclose(kl_only, ref, atol=2e-3), (kl_only, ref)
