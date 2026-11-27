"""Perplexity / cross-entropy of a local causal LM on held-out text.

CE = -1/N * sum log P(x_i | x_<i);  PPL = exp(CE).
Run on (a) held-out reference answers (in-domain target format) and
(b) BOE text from the OOD law (domain language).
"""

from __future__ import annotations

import math


def perplexity(model, tokenizer, texts: list[str], max_len: int = 1024, stride: int = 512) -> dict:
    import torch

    nll, n_tok = 0.0, 0
    device = next(model.parameters()).device
    for text in texts:
        ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
        prev_end = 0
        for begin in range(0, len(ids), stride):
            end = min(begin + max_len, len(ids))
            trg_len = end - prev_end
            inp = ids[begin:end].unsqueeze(0).to(device)
            labels = inp.clone()
            labels[:, :-trg_len] = -100
            with torch.inference_mode():
                loss = model(input_ids=inp, labels=labels).loss
            valid = int((labels[:, 1:] != -100).sum())
            nll += float(loss) * valid
            n_tok += valid
            prev_end = end
            if end == len(ids):
                break
    ce = nll / max(1, n_tok)
    return {"cross_entropy": ce, "perplexity": math.exp(ce), "tokens": n_tok}
