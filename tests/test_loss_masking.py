"""Prompt tokens must carry label -100; target tokens must carry their ids.

Uses the real Qwen3 tokenizer + chat template (tokenizer files only, ~11 MB);
skipped when transformers or the network/cache is unavailable."""

import json

import pytest

from conftest import make_task

transformers = pytest.importorskip("transformers")

MODEL = "Qwen/Qwen3-4B"


@pytest.fixture(scope="module")
def tok():
    try:
        return transformers.AutoTokenizer.from_pretrained(MODEL)
    except Exception as e:  # offline
        pytest.skip(f"tokenizer unavailable: {e}")


def test_assistant_only_labels(tok, source, good_answer):
    from legal_distill.training.format_dataset import IGNORE_INDEX, build_messages, target_text, tokenize_example

    task = make_task(source)
    ex = tokenize_example(tok, build_messages(task), target_text(good_answer), 8192, enable_thinking=False)
    assert ex is not None
    n = ex["n_prompt"]
    labels = ex["labels"]
    assert all(l == IGNORE_INDEX for l in labels[:n])
    assert all(l != IGNORE_INDEX for l in labels[n:])
    assert labels[n:] == ex["input_ids"][n:]
    target = tok.decode(labels[n:])
    assert json.loads(target.split("<|im_end|>")[0]) == good_answer
    assert target.rstrip().endswith("<|im_end|>")
    prompt = tok.decode(ex["input_ids"][:n])
    assert prompt.rstrip().endswith("</think>")  # Qwen3 non-thinking generation prompt
    assert "<|im_start|>assistant" in prompt and good_answer["answer"] not in prompt


def test_overlong_examples_dropped_not_truncated(tok, source, good_answer):
    from legal_distill.training.format_dataset import build_messages, target_text, tokenize_example

    assert tokenize_example(tok, build_messages(make_task(source)), target_text(good_answer), 64) is None


def test_collator_pads_labels_with_ignore(tok, source, good_answer):
    pytest.importorskip("torch")
    from legal_distill.training.format_dataset import PadCollator, build_messages, target_text, tokenize_example

    a = tokenize_example(tok, build_messages(make_task(source)), target_text(good_answer), 8192)
    b = dict(a, input_ids=a["input_ids"][:-5], attention_mask=a["attention_mask"][:-5], labels=a["labels"][:-5])
    batch = PadCollator(tok.pad_token_id or 0)([a, b])
    assert batch["labels"][1, -5:].tolist() == [-100] * 5
    assert batch["attention_mask"][1, -5:].tolist() == [0] * 5
