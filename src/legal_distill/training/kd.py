"""Optional logit distillation from a larger same-tokenizer Qwen teacher.

Claude does not expose logits, so the Claude signal reaches the student only
through SFT targets. A larger Qwen3 (e.g. 8B, 4-bit) shares the student's
tokenizer, so we can add a sparse KL term on its top-k next-token
distribution over the *teacher-written target tokens*:

    loss = (1 - alpha) * CE(student, target) + alpha * T^2 * KL(p_teacher^T || p_student^T)

The teacher's top-k log-probs are precomputed in a separate pass (teacher and
student never share the 16 GB GPU) and cached to disk.
"""

from __future__ import annotations

from pathlib import Path

IGNORE_INDEX = -100


def sparse_kd_loss(student_logits, labels, t_ids, t_logprobs, temperature: float):
    """student_logits [B,L,V]; labels [B,L]; t_ids/t_logprobs [B,L,K] where position i
    holds the teacher's distribution for token i+1 (same alignment as logits)."""
    import torch
    import torch.nn.functional as F

    logits = student_logits[:, :-1].float() / temperature
    mask = (labels[:, 1:] != IGNORE_INDEX).float()
    ids = t_ids[:, :-1]
    p_t = F.softmax(t_logprobs[:, :-1].float() / temperature, dim=-1)  # renormalised over top-k
    s_lp = F.log_softmax(logits, dim=-1).gather(-1, ids)
    kl = (p_t * (torch.log(p_t.clamp_min(1e-12)) - s_lp)).sum(-1)
    return (kl * mask).sum() / mask.sum().clamp_min(1.0)


def precompute_teacher_topk(teacher_id: str, examples: list[dict], top_k: int, out_path: str | Path,
                            load_in_4bit: bool = True) -> Path:
    """Run the Qwen teacher once over tokenized examples; store top-k per position."""
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                           bnb_4bit_compute_dtype=torch.bfloat16) if load_in_4bit else None
    model = AutoModelForCausalLM.from_pretrained(teacher_id, quantization_config=q, device_map="auto",
                                                 dtype=torch.bfloat16)
    model.eval()
    cache = {}
    with torch.inference_mode():
        for ex in examples:
            ids = torch.tensor([ex["input_ids"]], device=model.device)
            logits = model(input_ids=ids).logits[0].float()
            lp = torch.log_softmax(logits, dim=-1)
            vals, idx = lp.topk(top_k, dim=-1)
            start = ex["n_prompt"] - 1  # only positions predicting target tokens matter
            v = vals.cpu().tolist()
            i = idx.cpu().tolist()
            for pos in range(start):
                v[pos] = [-1e4] * top_k
                i[pos] = [0] * top_k
            cache[ex["task_id"]] = {"ids": i, "logprobs": v}
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, out_path)
    del model
    torch.cuda.empty_cache()
    return out_path


def attach_cache(examples: list[dict], cache_path: str | Path) -> list[dict]:
    import torch

    cache = torch.load(cache_path)
    for ex in examples:
        c = cache[ex["task_id"]]
        ex["teacher_topk_ids"], ex["teacher_topk_logprobs"] = c["ids"], c["logprobs"]
    return examples
