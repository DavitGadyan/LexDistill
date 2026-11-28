import json

from legal_distill.data.schemas import Critique
from legal_distill.teacher import session_teacher as st
from legal_distill.teacher.generator import Store


def test_roundtrip_validation_and_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(st, "repo_path", lambda p: tmp_path / p)
    store = Store(tmp_path / "t.sqlite")
    jobs = [(f"c:v1:{i}", "critique", f"t{i}", "claude-sonnet-5-5", "prompt text", Critique, "low") for i in range(3)]
    paths = st.export_jobs(store, jobs, "SYS", batch_size=2)
    assert len(paths) == 2
    ok = _valid_critique()
    out = tmp_path / st.ROOT / "outbox" / "b.jsonl"
    out.write_text("\n".join([json.dumps({"job_id": "c:v1:0", "output": ok}),
                              json.dumps({"job_id": "c:v1:1", "output": {"nope": 1}}),
                              "not json"]) + "\n")
    stats = st.import_outputs(store, {j[0]: j for j in jobs}, "v1")
    assert stats["ok"] == 1 and stats["invalid"] == 2
    row = store.rows("critique")[0]
    assert json.loads(row["request"])["channel"] == st.CHANNEL and row["cost_usd"] == 0
    # resume: the done job is not re-exported
    again = st.export_jobs(store, jobs, "SYS", batch_size=10)
    assert sum(1 for p in again for _ in open(p)) == 2


def _valid_critique():
    return {"factual_consistency": 90, "completeness": 85, "jurisdiction_date_handling": 90, "clarity": 80,
            "critical": False, "problems": []}
