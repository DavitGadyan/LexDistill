"""One generation interface for local Qwen (base / +LoRA adapter) and Claude.

Every call returns a Generation with the parsed answer (or parse error) plus
latency telemetry: latency, TTFT (local streaming only), output tokens,
mean token log-prob (local), cost (Claude, from API usage), peak VRAM.
"""

from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import asdict, dataclass, field

from ..data.schemas import TaskRecord, answer_model_for
from ..training.format_dataset import STUDENT_SYSTEM, build_messages, render_prompt

THINK_RX = re.compile(r"<think>.*?</think>", re.S)


@dataclass
class Generation:
    text: str
    answer: dict | None
    parse_error: str | None
    latency_s: float
    ttft_s: float | None = None
    output_tokens: int | None = None
    input_tokens: int | None = None
    thinking_tokens: int | None = None
    mean_logprob: float | None = None
    cost_usd: float = 0.0
    peak_vram_gb: float | None = None
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def extract_json(text: str) -> tuple[dict | None, str | None]:
    t = THINK_RX.sub("", text).strip()
    t = re.sub(r"^```(?:json)?|```$", "", t.strip(), flags=re.M).strip()
    try:
        return json.loads(t), None
    except json.JSONDecodeError:
        pass
    i, j = t.find("{"), t.rfind("}")
    if i >= 0 and j > i:
        try:
            return json.loads(t[i: j + 1]), None
        except json.JSONDecodeError as e:
            return None, f"json_error: {e}"
    return None, "no_json_object"


class HFBackend:
    """Local Qwen3 student. mode: no_think | think."""

    def __init__(self, model_id: str, adapter: str | None = None, load_in_4bit: bool = True,
                 enable_thinking: bool = False, max_new_tokens: int = 1536, revision: str = "main",
                 schema_in_prompt: bool = False):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.torch = torch
        self.enable_thinking = enable_thinking
        self.schema_in_prompt = schema_in_prompt  # eval-only fairer baseline: show the JSON schema in the prompt
        self.max_new_tokens = max_new_tokens * (3 if enable_thinking else 1)
        src = adapter or model_id
        self.tok = AutoTokenizer.from_pretrained(src if adapter else model_id, revision=None if adapter else revision,
                                                 **({"fix_mistral_regex": True} if "mistral" in model_id.lower() else {}))
        q = None
        if load_in_4bit and torch.cuda.is_available():
            q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                   bnb_4bit_compute_dtype=torch.bfloat16)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, revision=revision, quantization_config=q, dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None)
        if adapter:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()
        self.label = f"{model_id}{'+' + adapter if adapter else ''}"

    def generate_messages(self, messages: list[dict], temperature: float = 0.0, seed: int | None = None) -> Generation:
        from transformers import TextIteratorStreamer

        torch = self.torch
        prompt = render_prompt(self.tok, messages, self.enable_thinking)
        enc = self.tok(prompt, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        streamer = TextIteratorStreamer(self.tok, skip_prompt=True, skip_special_tokens=True)
        if seed is not None:
            torch.manual_seed(seed)
        kw = dict(**enc, max_new_tokens=self.max_new_tokens, streamer=streamer, return_dict_in_generate=True,
                  output_scores=True, pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
        if temperature > 0:
            kw.update(do_sample=True, temperature=temperature, top_p=0.95)
        else:
            kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        result: dict = {}

        def run():
            result["out"] = self.model.generate(**kw)

        t0 = time.perf_counter()
        th = threading.Thread(target=run)
        th.start()
        ttft, chunks = None, []
        for piece in streamer:
            if ttft is None and piece:
                ttft = time.perf_counter() - t0
            chunks.append(piece)
        th.join()
        latency = time.perf_counter() - t0
        out = result["out"]
        gen_ids = out.sequences[0, enc["input_ids"].shape[1]:]
        # mean log-prob of chosen tokens: a model-internal confidence signal
        lps = []
        for step, scores in enumerate(out.scores):
            if step >= len(gen_ids):
                break
            lp = torch.log_softmax(scores[0].float(), dim=-1)[gen_ids[step]]
            lps.append(float(lp))
        text = "".join(chunks)
        think_tokens = None
        if self.enable_thinking and "</think>" in text:
            think_tokens = len(self.tok(text.split("</think>")[0], add_special_tokens=False)["input_ids"])
        ans, err = extract_json(text)
        return Generation(
            text=text, answer=ans, parse_error=err, latency_s=latency, ttft_s=ttft, output_tokens=len(gen_ids),
            input_tokens=int(enc["input_ids"].shape[1]), thinking_tokens=think_tokens,
            mean_logprob=sum(lps) / len(lps) if lps else None,
            peak_vram_gb=round(torch.cuda.max_memory_allocated() / 1024 ** 3, 3) if torch.cuda.is_available() else None,
        )

    def generate(self, task: TaskRecord, temperature: float = 0.0, seed: int | None = None) -> Generation:
        msgs = build_messages(task)
        if self.schema_in_prompt:
            import json

            from ..data.schemas import answer_model_for

            tt = task.task_type.value if hasattr(task.task_type, "value") else task.task_type
            msgs[-1]["content"] += "\n\nJSON SCHEMA:\n" + json.dumps(answer_model_for(tt).model_json_schema(),
                                                                        ensure_ascii=False)
        return self.generate_messages(msgs, temperature, seed)


class ClaudeBackend:
    """Claude via structured outputs on the same task prompt the student sees."""

    def __init__(self, model: str, effort: str = "medium", max_tokens: int = 16000):
        from ..teacher.anthropic_client import ClaudeClient

        self.model, self.effort, self.max_tokens = model, effort, max_tokens
        self.client = ClaudeClient(fallback_model=None)
        self.label = f"{model}@{effort}"

    async def agenerate(self, task: TaskRecord) -> Generation:
        from ..teacher.generator import render_answer_prompt

        tt = task.task_type.value if hasattr(task.task_type, "value") else task.task_type
        res = await self.client.structured(self.model, STUDENT_SYSTEM, render_answer_prompt(task),
                                           answer_model_for(tt), self.effort, self.max_tokens)
        return Generation(text=res.raw_text, answer=res.parsed, parse_error=res.error, latency_s=res.latency_s,
                          ttft_s=None, output_tokens=res.usage.get("output_tokens"),
                          input_tokens=res.usage.get("input_tokens"), cost_usd=res.cost_usd,
                          extra={"stop_reason": res.stop_reason})
