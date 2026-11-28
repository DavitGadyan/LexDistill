"""Logit distillation (top-k KD) from a larger same-tokenizer Qwen3 teacher.

Claude does not expose logits, so Claude's signal reaches the student only through the SFT targets
(sequence-level distillation). A larger Qwen3 that was itself distilled from Claude (e.g. Qwen3-8B + its
E-run LoRA adapter) shares the student's tokenizer and chat template, so we can add a sparse KL term on its
top-k next-token distribution over the *teacher-written target tokens* (two-stage distillation:
Claude -> Qwen3-8B -> Qwen3-4B/1.7B):

    loss = (1 - alpha) * CE(student, target) + alpha * T^2 * KL(p_teacher^T || p_student^T)

The teacher's top-k log-probs are precomputed in a separate pass (teacher and student never share the
16 GB GPU) and cached to disk, for answer positions only (int32 ids + fp16 log-probs, ~0.1 MB/example).
"""

from __future__ import annotations

from pathlib import Path

IGNORE_INDEX = -100


def kd_completion_loss(model, inputs, t_ids, t_lp, temperature: float, alpha: float, num_items_in_batch=None,
                       return_outputs: bool = False):
    """CE + sparse KL computed on answer positions only (logits_to_keep, as completion_only_loss).

    t_ids/t_lp: [B, L, K] where position i holds the teacher's distribution for token i+1; positions without
    teacher data have t_lp = -1e4 everywhere and are masked by the labels anyway.
    """
    import torch
    import torch.nn.functional as F

    labels = inputs["labels"]
    L = labels.shape[1]
    has = (labels != IGNORE_INDEX).any(dim=0).nonzero()
    first = int(has[0]) if len(has) else L - 1
    k = L - first + 1
    out = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"], logits_to_keep=k)
    logits = out.logits[:, :-1, :].float()            # positions L-k .. L-2
    target = labels[:, L - k + 1:]                     # tokens   L-k+1 .. L-1
    ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1), ignore_index=IGNORE_INDEX,
                         reduction="sum")
    n_tok = (target != IGNORE_INDEX).sum()
    denom = num_items_in_batch if num_items_in_batch is not None else n_tok
    ce = ce / torch.as_tensor(denom, device=ce.device).clamp(min=1)

    ids = t_ids[:, L - k:L - 1].long()
    lp_t = t_lp[:, L - k:L - 1].float()
    mask = (target != IGNORE_INDEX).float()
    p_t = F.softmax(lp_t / temperature, dim=-1)        # renormalised over the teacher's top-k
    s_lp = F.log_softmax(logits / temperature, dim=-1).gather(-1, ids)
    kl = (p_t * (torch.log(p_t.clamp_min(1e-12)) - s_lp)).sum(-1)
    kl = (kl * mask).sum() / mask.sum().clamp_min(1.0)
    loss = (1 - alpha) * ce + alpha * temperature ** 2 * kl
    return (loss, out) if return_outputs else loss


def precompute_teacher_topk(teacher_id: str, examples: list[dict], top_k: int, out_path: str | Path,
                            load_in_4bit: bool = True, adapter: str | None = None, revision: str | None = None) -> Path:
    """Run the Qwen teacher (optionally + LoRA adapter) once; store top-k for answer positions only."""
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                           bnb_4bit_compute_dtype=torch.bfloat16) if load_in_4bit else None
    model = AutoModelForCausalLM.from_pretrained(teacher_id, revision=revision, quantization_config=q,
                                                 device_map={"": 0}, dtype=torch.bfloat16)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    cache = {}
    with torch.inference_mode():
        for ex in examples:
            ids = torch.tensor([ex["input_ids"]], device=model.device)
            start = ex["n_prompt"] - 1                     # logit position predicting the first answer token
            n = len(ex["input_ids"]) - start
            logits = model(input_ids=ids, logits_to_keep=n).logits[0, : n - 1].float()
            vals, idx = torch.log_softmax(logits, dim=-1).topk(top_k, dim=-1)
            cache[ex["task_id"]] = {"start": start, "ids": idx.to(torch.int32).cpu(), "lp": vals.to(torch.float16).cpu()}
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, out_path)
    del model
    torch.cuda.empty_cache()
    return out_path


def attach_cache(examples: list[dict], cache_path: str | Path) -> list[dict]:
    """Attach the sparse teacher entries; PadCollator expands them to dense [B, L, K]."""
    import torch

    cache = torch.load(cache_path)
    for ex in examples:
        c = cache[ex["task_id"]]
        ex["kd_start"], ex["kd_ids"], ex["kd_lp"] = c["start"], c["ids"], c["lp"]
    return examples
