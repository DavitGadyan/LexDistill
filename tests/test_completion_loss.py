"""completion_only_loss must equal the model's own causal-LM loss (it only skips prompt logits)."""
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


def test_completion_only_loss_matches_builtin():
    from legal_distill.training.train_sft import completion_only_loss

    torch.manual_seed(0)
    cfg = transformers.Qwen3Config(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, head_dim=8)
    m = transformers.Qwen3ForCausalLM(cfg).eval()
    ids = torch.randint(0, 97, (2, 20))
    labels = ids.clone()
    labels[0, :12] = -100
    labels[1, :15] = -100
    labels[1, 18:] = -100  # right padding
    att = torch.ones_like(ids)
    att[1, 18:] = 0
    inputs = {"input_ids": ids, "attention_mask": att, "labels": labels}
    n = int((labels[:, 1:] != -100).sum())
    ref = m(**inputs, num_items_in_batch=n).loss
    got = completion_only_loss(m, inputs, num_items_in_batch=n)
    assert torch.allclose(ref, got, atol=1e-5), (ref, got)
    assert torch.allclose(m(**inputs).loss, completion_only_loss(m, inputs), atol=1e-5)


def test_chunked_loss_matches_value_and_grads():
    from legal_distill.training.train_sft import chunked_completion_loss, completion_only_loss

    torch.manual_seed(0)
    cfg = transformers.Qwen3Config(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, head_dim=8, tie_word_embeddings=False)
    m = transformers.Qwen3ForCausalLM(cfg).eval()
    ids = torch.randint(0, 97, (2, 20))
    labels = ids.clone()
    labels[0, :6] = -100
    labels[1, :9] = -100
    labels[1, 18:] = -100
    att = torch.ones_like(ids)
    att[1, 18:] = 0
    inputs = {"input_ids": ids, "attention_mask": att, "labels": labels}
    n = int((labels[:, 1:] != -100).sum())
    ref = completion_only_loss(m, inputs, num_items_in_batch=n)
    ref.backward()
    g_ref = [p.grad.clone() for p in m.parameters()]
    m.zero_grad()
    got = chunked_completion_loss(m, inputs, num_items_in_batch=n, chunk=4)  # several chunks, one fully masked
    got.backward()
    assert torch.allclose(ref, got, atol=1e-5), (ref, got)
    for a, p in zip(g_ref, m.parameters()):
        assert torch.allclose(a, p.grad, atol=1e-5)
    loss, out = chunked_completion_loss(m, inputs, return_outputs=True)
    assert torch.allclose(loss, out["loss"])
