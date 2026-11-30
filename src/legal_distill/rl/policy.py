"""Load a QLoRA student (4-bit base + LoRA adapter) for sampling or preference/RL training, and
compute per-token log-probs of a completion given a prompt.

The policy adapter is always named "default" so save_pretrained() writes a plain adapter dir that
run_eval / HFBackend load unchanged. GRPO also loads a frozen copy of the initial adapter as "ref".
"""

from __future__ import annotations

import json
from pathlib import Path

from ..config import repo_path
from ..data.schemas import TaskRecord
from ..training.format_dataset import build_messages, end_of_turn, render_prompt

POLICY, REF = "default", "ref"


def adapter_meta(adapter_dir: str | Path) -> dict:
    p = Path(repo_path(adapter_dir)) / "lexdistill_meta.json"
    return json.loads(p.read_text()) if p.exists() else {}


def load_tokenizer(adapter_dir: str | Path, base_id: str):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(repo_path(adapter_dir)),
                                        **({"fix_mistral_regex": True} if "mistral" in base_id.lower() else {}))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_policy(adapter_dir: str | Path, trainable: bool = False, with_ref: bool = False,
                gradient_checkpointing: bool = True, load_in_4bit: bool = True):
    """-> (tokenizer, PeftModel, meta). Base checkpoint/revision come from the adapter's lexdistill_meta.json."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    meta = adapter_meta(adapter_dir)
    base_id, rev = meta["base_model_id"], meta.get("base_revision") or "main"
    tok = load_tokenizer(adapter_dir, base_id)
    cuda = torch.cuda.is_available()
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                           bnb_4bit_compute_dtype=torch.bfloat16) if (load_in_4bit and cuda) else None
    model = AutoModelForCausalLM.from_pretrained(base_id, revision=rev, quantization_config=q,
                                                 dtype=torch.bfloat16 if cuda else torch.float32,
                                                 device_map={"": 0} if cuda else None)
    model.config.use_cache = not trainable
    for p in model.parameters():
        p.requires_grad = False
    if trainable and gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model = PeftModel.from_pretrained(model, str(repo_path(adapter_dir)), adapter_name=POLICY, is_trainable=trainable)
    if with_ref:
        model.load_adapter(str(repo_path(adapter_dir)), adapter_name=REF, is_trainable=False)
    use_adapter(model, POLICY, trainable)
    for m in model.modules():  # no dropout: policy and reference log-probs must be comparable (as TRL does)
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
    return tok, model, meta


def use_adapter(model, name: str, policy_trainable: bool = True) -> None:
    """Activate an adapter. Grad flags are set explicitly: only the policy's LoRA weights ever train."""
    model.set_adapter(name)
    for n, p in model.named_parameters():
        if "lora_" in n:
            p.requires_grad = policy_trainable and f".{POLICY}." in n


def prompt_ids(tok, task: TaskRecord | dict, enable_thinking: bool = False) -> list[int]:
    if isinstance(task, dict):
        task = TaskRecord(**task)
    return tok(render_prompt(tok, build_messages(task), enable_thinking), add_special_tokens=False)["input_ids"]


def completion_ids(tok, text: str) -> list[int]:
    """Completion exactly as SFT targets end: text + end-of-turn + newline."""
    return tok(text.strip() + end_of_turn(tok) + "\n", add_special_tokens=False)["input_ids"]


def token_logps(model, p_ids: list[int], c_ids: list[int]):
    """Per-token log p(c_t | prompt, c_<t) as a 1-D float32 tensor of len(c_ids). Grad flows if enabled."""
    import torch

    dev = next(model.parameters()).device
    ids = torch.tensor([p_ids + c_ids], device=dev)
    k = len(c_ids) + 1
    out = model(input_ids=ids, attention_mask=torch.ones_like(ids), logits_to_keep=k)
    logits = out.logits[0, :-1].float()               # predicts the k-1 = len(c_ids) completion tokens
    tgt = ids[0, -len(c_ids):]
    return logits.gather(-1, tgt[:, None]).squeeze(-1) - torch.logsumexp(logits, dim=-1)
