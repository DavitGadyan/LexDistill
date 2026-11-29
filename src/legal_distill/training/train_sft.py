"""QLoRA SFT of the Qwen3 student on accepted teacher answers (build.md §10).

Implementation note: we use `transformers.Trainer` with our own tokenisation
(format_dataset.py) instead of TRL's SFTTrainer so that (a) the response-only
mask is explicit and unit-tested, and (b) the optional sparse-KD loss can be
added in `compute_loss`. Everything else follows build.md: 4-bit NF4 +
double-quant, bf16 compute, LoRA r=16/alpha=32 on q/k/v/o, gradient
checkpointing, paged 8-bit AdamW, cosine schedule, OOM fallback ladder.

This is QLoRA adapter fine-tuning, not full-parameter fine-tuning.
"""

from __future__ import annotations

import copy
import json
import os
import time
from pathlib import Path

import yaml

from ..config import dataset_cfg, repo_path
from ..telemetry import get_logger, new_run_id, read_jsonl, run_metadata
from .format_dataset import PadCollator, build_tokenized
from .gpu_utils import PowerSampler, bf16_supported, reset_peak, vram_snapshot

log = get_logger("train")


def load_cfg(path: str | Path) -> dict:
    with open(repo_path(path), encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_revision(model_id: str, revision: str) -> str:
    try:
        from huggingface_hub import model_info

        return model_info(model_id, revision=revision).sha or revision
    except Exception:
        return revision


def apply_ladder_step(cfg: dict, step: dict) -> dict:
    cfg = copy.deepcopy(cfg)
    for k, v in step.items():
        if k == "model_id":
            cfg["student"]["model_id"] = v
        elif k == "lora_target_modules":
            cfg["lora"]["target_modules"] = v
        else:
            cfg["training"][k] = v
    return cfg


def completion_only_loss(model, inputs, num_items_in_batch=None, return_outputs=False):
    """Causal-LM loss that projects only the answer positions through lm_head.

    Prompts are ~1-3k tokens and answers ~0.5k, and labels are -100 on every prompt token, so the full
    [seq x 152k-vocab] logits tensor is mostly wasted memory (~2 GB in fp32 at 3k tokens). We keep only the
    last K positions (K covers the earliest label in the batch) via `logits_to_keep`. Same value as the
    built-in loss: summed token CE / num_items_in_batch when the Trainer passes it, else the mean.
    """
    import torch
    import torch.nn.functional as F

    labels = inputs["labels"]
    L = labels.shape[1]
    has = (labels != -100).any(dim=0).nonzero()
    first = int(has[0]) if len(has) else L - 1
    k = L - first + 1  # logits at positions first-1 .. L-1 predict tokens first .. L
    out = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"], logits_to_keep=k)
    logits = out.logits[:, :-1, :].float()          # positions L-k .. L-2
    target = labels[:, L - k + 1:]                    # tokens   L-k+1 .. L-1
    ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1), ignore_index=-100, reduction="sum")
    denom = num_items_in_batch if num_items_in_batch is not None else (target != -100).sum()
    loss = ce / torch.as_tensor(denom, device=ce.device).clamp(min=1)
    return (loss, out) if return_outputs else loss


def chunked_completion_loss(model, inputs, num_items_in_batch=None, return_outputs=False, chunk: int = 256):
    """completion_only_loss, but the answer-position logits are never materialised all at once.

    With a ~150k vocabulary, ~1k answer tokens give a [1k x 152k] fp32 logits tensor (~0.6 GB) plus its
    softmax and gradient (~2 GB together). Here the decoder runs once, then lm_head + cross-entropy run on
    `chunk` positions at a time under activation checkpointing, so only one chunk's logits are alive.
    Same value and gradients as completion_only_loss. Only for models whose logits are a plain
    lm_head(hidden) (no softcapping / logit scaling): Qwen3, Mistral, Phi-3/4.
    """
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    labels = inputs["labels"]
    L = labels.shape[1]
    has = (labels != -100).any(dim=0).nonzero()
    first = int(has[0]) if len(has) else L - 1
    k = L - first + 1
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    hidden = base.model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]).last_hidden_state
    h = hidden[:, L - k:L - 1]                         # positions L-k .. L-2
    target = labels[:, L - k + 1:]                     # tokens   L-k+1 .. L-1
    lm_head = base.get_output_embeddings()

    def piece(hs, ts):
        lg = lm_head(hs).float()
        return F.cross_entropy(lg.reshape(-1, lg.shape[-1]), ts.reshape(-1), ignore_index=-100, reduction="sum")

    ce = h.new_zeros((), dtype=torch.float32)
    for s in range(0, h.shape[1], chunk):
        ts = target[:, s:s + chunk]
        if (ts != -100).any():
            ce = ce + checkpoint(piece, h[:, s:s + chunk], ts, use_reentrant=False)
    denom = num_items_in_batch if num_items_in_batch is not None else (target != -100).sum()
    loss = ce / torch.as_tensor(denom, device=ce.device).clamp(min=1)
    return (loss, {"loss": loss}) if return_outputs else loss


def _train_once(cfg: dict, train_rows: list[dict], val_rows: list[dict], out_dir: Path, run_dir: Path,
                max_examples: int | None) -> dict:
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer,
                              TrainerCallback, TrainingArguments)

    s, q, l, t, kd = cfg["student"], cfg["quantization"], cfg["lora"], cfg["training"], cfg.get("kd", {})
    revision = resolve_revision(s["model_id"], s.get("revision", "main"))
    tok = AutoTokenizer.from_pretrained(s["model_id"], revision=revision, trust_remote_code=s["trust_remote_code"],
                                        **({"fix_mistral_regex": True} if "mistral" in s["model_id"].lower() else {}))  # known upstream regex bug
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if max_examples:
        train_rows = train_rows[:max_examples]
    train_ex, dropped_tr = build_tokenized(tok, train_rows, t["max_seq_length"], s.get("enable_thinking", False))
    val_ex, dropped_va = build_tokenized(tok, val_rows, t["max_seq_length"], s.get("enable_thinking", False))
    log.info("tokenized train=%d (dropped %d over max_len) val=%d", len(train_ex), dropped_tr, len(val_ex))

    if kd.get("enabled"):
        from .kd import attach_cache, precompute_teacher_topk

        import hashlib

        tag = kd["teacher_model_id"].replace("/", "_") + ("+" + Path(kd["teacher_adapter"]).name if kd.get("teacher_adapter") else "")
        h = hashlib.sha1("|".join(sorted(e["task_id"] for e in train_ex)).encode()).hexdigest()[:8]
        cache = repo_path(kd["cache_dir"]) / f"{tag}_top{kd['top_k']}_{h}.pt"
        if not cache.exists():
            t_rev = resolve_revision(kd["teacher_model_id"], kd.get("teacher_revision", "main"))
            log.info("KD: precomputing teacher top-%d for %d examples -> %s", kd["top_k"], len(train_ex), cache)
            precompute_teacher_topk(kd["teacher_model_id"], train_ex, kd["top_k"], cache,
                                    adapter=str(repo_path(kd["teacher_adapter"])) if kd.get("teacher_adapter") else None,
                                    revision=t_rev)
        attach_cache(train_ex, cache)

    use_bf16 = t["bf16"] and bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    bnb = BitsAndBytesConfig(load_in_4bit=q["load_in_4bit"], bnb_4bit_quant_type=q["quant_type"],
                             bnb_4bit_use_double_quant=q["double_quant"], bnb_4bit_compute_dtype=compute_dtype)
    reset_peak()
    model = AutoModelForCausalLM.from_pretrained(s["model_id"], revision=revision, quantization_config=bnb,
                                                 device_map={"": 0}, dtype=compute_dtype,
                                                 trust_remote_code=s["trust_remote_code"])
    model.config.use_cache = False
    if t.get("upcast_embeddings", True):
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=t["gradient_checkpointing"])
    else:
        # prepare_model_for_kbit_training upcasts every non-quantized weight to fp32. For 12-14B models with
        # ~131-152k vocabularies the frozen embed_tokens + lm_head then need ~5-6 GB, which OOMs 16 GB (the
        # upcast itself fails). They are frozen, so do the same preparation but leave them in the compute dtype.
        for prm in model.parameters():
            prm.requires_grad = False
        if t["gradient_checkpointing"]:
            model.gradient_checkpointing_enable()
            model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=l["r"], lora_alpha=l["alpha"], lora_dropout=l["dropout"],
                                             target_modules=l["target_modules"], bias="none", task_type="CAUSAL_LM"))
    trainable, total = model.get_nb_trainable_parameters()

    log_path = run_dir / "trainer_log.jsonl"

    class VramLog(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kw):
            with open(log_path, "a") as f:
                f.write(json.dumps({"step": state.global_step, "epoch": state.epoch, **(logs or {}),
                                    **vram_snapshot(), "ts": time.time()}) + "\n")

    class KDTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            t_ids = inputs.pop("teacher_topk_ids", None)
            t_lp = inputs.pop("teacher_topk_logprobs", None)
            if t_ids is None:  # plain SFT, and KD runs' eval batches (no teacher cache for validation rows)
                fn = chunked_completion_loss if t.get("chunked_loss") else completion_only_loss
                return fn(model, inputs, kwargs.get("num_items_in_batch"), return_outputs)
            from .kd import kd_completion_loss

            return kd_completion_loss(model, inputs, t_ids, t_lp, kd["temperature"], kd["alpha"],
                                      kwargs.get("num_items_in_batch"), return_outputs)

    args = TrainingArguments(
        output_dir=str(out_dir), per_device_train_batch_size=t["per_device_train_batch_size"],
        per_device_eval_batch_size=1, gradient_accumulation_steps=t["gradient_accumulation_steps"],
        learning_rate=t["learning_rate"], num_train_epochs=t["num_train_epochs"], warmup_steps=float(t["warmup_ratio"]),  # transformers 5: float<1 = ratio
        weight_decay=t["weight_decay"], lr_scheduler_type=t["lr_scheduler_type"],
        gradient_checkpointing=t["gradient_checkpointing"], logging_steps=t["logging_steps"],
        eval_strategy=t["eval_strategy"] if val_ex else "no", eval_steps=t["eval_steps"],
        save_steps=t["save_steps"], save_total_limit=t["save_total_limit"], bf16=use_bf16, fp16=not use_bf16,
        optim=t["optim"], seed=t["seed"], report_to=[], remove_unused_columns=False,
        prediction_loss_only=True, load_best_model_at_end=bool(val_ex), metric_for_best_model="eval_loss" if val_ex else None,
        max_steps=int(os.getenv("LEXDISTILL_MAX_STEPS", "-1")),  # smoke runs only; -1 = full epochs
    )
    strip = lambda exs: [{k: v for k, v in e.items() if k not in ("task_id", "n_prompt")} for e in exs]  # kd_* kept for the collator
    trainer = KDTrainer(model=model, args=args, train_dataset=strip(train_ex), eval_dataset=strip(val_ex) or None,
                        data_collator=PadCollator(tok.pad_token_id), callbacks=[VramLog()])
    t0 = time.time()
    with PowerSampler() as power:
        result = trainer.train()
    train_s = time.time() - t0
    eval_metrics = trainer.evaluate() if val_ex else {}
    trainer.model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    return {
        "base_model_id": s["model_id"], "base_revision": revision, "train_examples": len(train_ex),
        "dropped_over_max_len": dropped_tr, "val_examples": len(val_ex), "trainable_params": trainable,
        "total_params": total, "train_runtime_s": round(train_s, 1), "train_metrics": result.metrics,
        "eval_metrics": eval_metrics, "loss_per_token": True, "vram": vram_snapshot(), "power": power.summary(), "bf16": use_bf16,
        "kd": kd if kd.get("enabled") else None,
    }


def train(config_path: str, experiment: str, max_examples: int | None = None, output_dir: str | None = None) -> dict:
    import torch

    cfg = load_cfg(config_path)
    ds = dataset_cfg()
    # LEXDISTILL_TRAIN_FILE pins a snapshot (e.g. the E3 rows for the model sweep) while new data is prepared
    train_rows = read_jsonl(repo_path(os.getenv("LEXDISTILL_TRAIN_FILE") or ds["paths"]["train"]))
    val_rows = read_jsonl(repo_path(ds["paths"]["validation"]))
    if not train_rows:
        raise RuntimeError("no training rows; run `lexdistill prepare-data` first")
    run_id = new_run_id(experiment)
    run_dir = repo_path("experiments") / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    out_dir = repo_path(output_dir or f"{cfg['output']['dir']}-{experiment}")
    manifest = json.loads(repo_path("data/processed/split_manifest.json").read_text()) \
        if repo_path("data/processed/split_manifest.json").exists() else {}

    attempts = [{}] + cfg.get("oom_ladder", [])
    history = []
    for step in attempts:
        cur = apply_ladder_step(cfg, step) if step else cfg
        try:
            log.info("training attempt with overrides %s", step or "none")
            info = _train_once(cur, train_rows, val_rows, out_dir, run_dir, max_examples)
            break
        except torch.cuda.OutOfMemoryError as e:
            history.append({"overrides": step, "error": "CUDA OOM", "detail": str(e)[:300]})
            log.warning("CUDA OOM — trying next fallback step: %s", str(e)[:300])
        # Free the failed attempt only after the except block: the live exception's traceback still
        # references the model/optimizer frames, so collecting inside `except` frees nothing.
        import gc

        gc.collect()
        torch.cuda.empty_cache()
    else:
        raise RuntimeError(f"all OOM fallback steps failed: {history}")

    meta = run_metadata({"run_id": run_id, "experiment": experiment, "config": cur, "oom_history": history,
                         "dataset_hash": manifest.get("dataset_hash"), "adapter_dir": str(out_dir),
                         "max_examples": max_examples, **info})
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    (Path(out_dir) / "lexdistill_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    try:
        import mlflow

        mlflow.set_experiment("lexdistill")
        with mlflow.start_run(run_name=run_id):
            mlflow.log_params({"experiment": experiment, "base": info["base_model_id"],
                               "train_examples": info["train_examples"]})
            mlflow.log_metrics({k: v for k, v in {**info["train_metrics"], **info["eval_metrics"]}.items()
                                if isinstance(v, (int, float))})
    except Exception as e:  # mlflow optional
        log.info("mlflow logging skipped: %s", e)
    return meta
