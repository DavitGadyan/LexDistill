from legal_distill.data.split import group_key, leakage_report, split_rows


def row(i, chunk, law="BOE-A-2000-544", origin="llm", tt="statute_qa", model="claude-sonnet-5-5"):
    return {"task": {"task_id": f"t{i}", "task_type": tt, "origin": origin,
                     "source": {"chunk_id": chunk, "law_id": law}}, "model": model}


def test_no_chunk_crosses_splits_and_ood_held_out():
    rows = [row(i, f"c{i % 30}", model="claude-opus-5-5" if i % 5 == 0 else "claude-sonnet-5-5") for i in range(300)]
    rows += [row(1000 + i, f"o{i}", law="BOE-A-2007-4184") for i in range(20)]
    rows += [row(2000 + i, "det", origin="deterministic", tt="tax_computation") for i in range(40)]
    s = split_rows(rows, {"train": 0.8, "validation": 0.1, "test": 0.1}, 42, ["BOE-A-2007-4184"], {"claude-opus-5-5"})
    rep = leakage_report(s)
    assert rep["train_test_overlap"] == 0 and rep["train_val_overlap"] == 0 and rep["val_test_overlap"] == 0
    assert len(s["ood"]) == 20 and rep["ood_in_train"] == 0
    assert all(r["task"]["source"]["law_id"] != "BOE-A-2007-4184" for r in s["train"])
    assert all(r in s["test"] for r in s["gold"]) and all(r["model"] == "claude-opus-5-5" or r["task"].get("origin") == "deterministic" for r in s["gold"])
    assert sum(len(s[k]) for k in ("train", "validation", "test", "ood")) == len(rows)
    # deterministic instances are grouped individually
    assert group_key(rows[-1]).startswith("det:")
    assert any(r["task"]["task_type"] == "tax_computation" for r in s["test"])
