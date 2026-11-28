"""Turn accepted (task, teacher answer) rows into tokenized SFT examples.

Prompt  = tokenizer.apply_chat_template([system, user], add_generation_prompt=True,
                                        enable_thinking=<cfg>)
          i.e. exactly the string the student sees at inference time (for Qwen3
          non-thinking this already ends with the empty <think></think> block).
Target  = compact JSON answer + the template's end-of-turn token.
Labels  = -100 on every prompt token; target tokens carry the loss.

We never hand-write role tokens; the official chat template produces them.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..config import repo_path
from ..data.schemas import TaskRecord

IGNORE_INDEX = -100

STUDENT_SYSTEM = (
    "Eres un asistente de investigación sobre extranjería e impuestos de autónomos en España. "
    "Responde SOLO con un objeto JSON válido según el esquema indicado. Usa únicamente el SOURCE y el SCENARIO; "
    "cita literalmente el SOURCE en evidence; no inventes artículos, cifras ni URLs; si falta información, "
    "márcalo y usa abstain=true. Responde en el idioma de la pregunta. No es asesoramiento jurídico."
)


def student_prompt_version() -> str:
    """v1 = teacher's user prompt only (no schema shown). v2 = + compact key/enum hint (LEXDISTILL_STUDENT_PROMPT=v2)."""
    import os

    return os.getenv("LEXDISTILL_STUDENT_PROMPT", "v1")


def schema_hint(task_type: str) -> str:
    """Compact rendering of the answer schema: keys (``?`` = optional) and allowed enum values, ~150-250 tokens."""
    from ..data.schemas import answer_model_for

    sch = answer_model_for(task_type).model_json_schema()
    defs = sch.get("$defs", {})

    def walk(node, depth=0):
        if "$ref" in node:
            node = defs[node["$ref"].split("/")[-1]]
        if "enum" in node or "const" in node:
            return "|".join(map(str, node.get("enum", [node.get("const")])))
        if node.get("type") == "array":
            return "[" + walk(node.get("items", {}), depth) + "]"
        if "anyOf" in node:
            return " or ".join(walk(n, depth) for n in node["anyOf"])
        if node.get("type") == "object" or "properties" in node:
            req = set(node.get("required", []))
            return "{" + ", ".join(f"{k}{'' if k in req else '?'}: {walk(v, depth + 1)}"
                                   for k, v in node.get("properties", {}).items()) + "}"
        return node.get("type", "any")

    return "JSON KEYS (exactly these; ? = optional; a|b = allowed values):\n" + walk(sch)


def build_messages(task: TaskRecord) -> list[dict[str, str]]:
    from ..teacher.generator import render_answer_prompt  # same user prompt as the teacher saw

    user = render_answer_prompt(task)
    if student_prompt_version() == "v2":
        tt = task.task_type.value if hasattr(task.task_type, "value") else task.task_type
        user += "\n\n" + schema_hint(tt)
    return [{"role": "system", "content": STUDENT_SYSTEM}, {"role": "user", "content": user}]


def target_text(answer: dict) -> str:
    return json.dumps(answer, ensure_ascii=False, separators=(",", ":"))


def end_of_turn(tokenizer) -> str:
    # Qwen chat templates close every turn with <|im_end|>; fall back to EOS.
    tok = "<|im_end|>"
    return tok if tok in tokenizer.get_vocab() else (tokenizer.eos_token or "")


def render_prompt(tokenizer, messages, enable_thinking: bool = False) -> str:
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    try:
        return tokenizer.apply_chat_template(messages, enable_thinking=enable_thinking, **kwargs)
    except TypeError:  # template without the enable_thinking switch
        return tokenizer.apply_chat_template(messages, **kwargs)


def tokenize_example(tokenizer, messages, answer_text: str, max_len: int, enable_thinking: bool = False) -> dict | None:
    prompt = render_prompt(tokenizer, messages, enable_thinking)
    completion = answer_text + end_of_turn(tokenizer) + "\n"
    p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    c_ids = tokenizer(completion, add_special_tokens=False)["input_ids"]
    if len(p_ids) + len(c_ids) > max_len:
        return None  # never truncate the target: a cut JSON teaches broken output
    return {
        "input_ids": p_ids + c_ids,
        "attention_mask": [1] * (len(p_ids) + len(c_ids)),
        "labels": [IGNORE_INDEX] * len(p_ids) + c_ids,
        "n_prompt": len(p_ids),
    }


def build_tokenized(tokenizer, rows: list[dict], max_len: int, enable_thinking: bool = False) -> tuple[list[dict], int]:
    out, dropped = [], 0
    for r in rows:
        task = TaskRecord(**r["task"])
        ex = tokenize_example(tokenizer, build_messages(task), target_text(r["answer"]), max_len, enable_thinking)
        if ex is None:
            dropped += 1
            continue
        ex["task_id"] = task.task_id
        out.append(ex)
    return out, dropped


class PadCollator:
    """Right-pad input_ids/attention_mask/labels (labels padded with -100)."""

    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch: list[dict]):
        import torch

        n = max(len(b["input_ids"]) for b in batch)

        def pad(seq, v):
            return seq + [v] * (n - len(seq))

        out = {
            "input_ids": torch.tensor([pad(b["input_ids"], self.pad_id) for b in batch]),
            "attention_mask": torch.tensor([pad(b["attention_mask"], 0) for b in batch]),
            "labels": torch.tensor([pad(b["labels"], IGNORE_INDEX) for b in batch]),
        }
        if "kd_ids" in batch[0]:  # optional sparse KD cache (answer positions only) -> dense [B, n, K]
            k = batch[0]["kd_ids"].shape[-1]
            ids = torch.zeros((len(batch), n, k), dtype=torch.int32)
            lp = torch.full((len(batch), n, k), -1e4, dtype=torch.float16)
            for i, b in enumerate(batch):
                s, m = b["kd_start"], b["kd_ids"].shape[0]
                ids[i, s:s + m], lp[i, s:s + m] = b["kd_ids"], b["kd_lp"]
            out["teacher_topk_ids"], out["teacher_topk_logprobs"] = ids, lp
        return out


def load_rows(path: str | Path) -> list[dict]:
    from ..telemetry import read_jsonl

    return read_jsonl(repo_path(path))
