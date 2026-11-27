"""Local ES immigration / autónomo-tax agent around the distilled student.

Pipeline (no external calls):
  1. search_corpus  — BM25 over the BOE chunks (accent-folded, ES/EN query)
  2. answer         — student answers with the retrieved chunks as SOURCE
  3. calculator     — every `result.steps[].formula` is re-evaluated with a
                      safe arithmetic evaluator; values and result_eur are
                      replaced by the recomputed numbers (program-aided)
  4. guardrails     — evidence/citation checks; unsupported answers are turned
                      into an abstention that recommends a professional
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

from rank_bm25 import BM25Okapi

from .. import DISCLAIMER
from ..data.builder import load_chunks
from ..data.schemas import SourceChunk, TaskRecord
from ..data.validators import check_answer
from ..verify.tax_calc import safe_eval

STOP = set("de la el los las y o en a que por para con un una del al se su sus es lo como mas más the of and to in for is on a an".split())


def _norm_tokens(s: str) -> list[str]:
    s = unicodedata.normalize("NFKD", s.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return [t for t in re.findall(r"\w+", s) if t not in STOP and len(t) > 1]


class CorpusIndex:
    def __init__(self, chunks: list[SourceChunk]):
        self.chunks = chunks
        self.bm25 = BM25Okapi([_norm_tokens(c.law_title + " " + " ".join(c.articles) + " " + c.text) for c in chunks])

    def search(self, query: str, k: int = 3) -> list[tuple[SourceChunk, float]]:
        scores = self.bm25.get_scores(_norm_tokens(query))
        top = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [(self.chunks[i], float(scores[i])) for i in top]


@lru_cache(maxsize=1)
def default_index() -> CorpusIndex:
    return CorpusIndex(load_chunks())


def merged_source(hits: list[SourceChunk], max_chars: int = 7000) -> SourceChunk:
    text, arts, laws = [], [], []
    for c in hits:
        if sum(len(t) for t in text) + len(c.text) > max_chars and text:
            break
        text.append(f"[{c.law_id}]\n{c.text}")
        arts += c.articles
        laws.append(c.law_id)
    return SourceChunk(chunk_id="rag:" + ",".join(c.chunk_id for c in hits), law_id="|".join(dict.fromkeys(laws)),
                       law_title="; ".join(dict.fromkeys(c.law_title for c in hits)), articles=arts,
                       text="\n\n".join(text), version_date=max((c.version_date or "") for c in hits) or None,
                       url=hits[0].url)


def recompute_steps(answer: dict) -> dict:
    res = answer.get("result", {})
    if res.get("kind") != "tax_computation":
        return answer
    for st in res.get("steps", []):
        try:
            st["value"] = round(safe_eval(st["formula"]), 2)
        except Exception:
            pass
    if res.get("steps"):
        res["result_eur"] = res["steps"][-1]["value"]
    return answer


def rag_task(task: TaskRecord, index: CorpusIndex, k: int = 3) -> tuple[TaskRecord, dict]:
    hits = index.search(task.question + " " + task.scenario, k)
    chunks = [h[0] for h in hits]
    t2 = task.model_copy(update={"source": merged_source(chunks)})
    hit = any(c.chunk_id == task.source.chunk_id for c in chunks) or any(c.law_id == task.source.law_id for c in chunks)
    return t2, {"retrieved": [c.chunk_id for c in chunks], "retrieval_hit": hit}


class Agent:
    def __init__(self, backend, index: CorpusIndex | None = None, k: int = 3):
        self.backend = backend
        self.index = index or default_index()
        self.k = k

    def ask(self, question: str, scenario: str = "", task_type: str = "statute_qa", language: str | None = None,
            as_of: str | None = None) -> dict:
        from ..config import dataset_cfg

        lang = language or ("es" if re.search(r"[¿¡ñáéíóú]|\b(que|el|la|de)\b", question.lower()) else "en")
        stub = TaskRecord(task_id="adhoc", task_type=task_type, language=lang, question=question, scenario=scenario,
                          source=self.index.chunks[0], template_family="adhoc",
                          as_of_date=as_of or dataset_cfg()["as_of_date"])
        task, meta = rag_task(stub, self.index, self.k)
        gen = self.backend.generate(task)
        ans = recompute_steps(gen.answer) if gen.answer else None
        rep = check_answer(task, ans)
        if rep.critical:
            ans = {"abstain": True, "answer": (
                "No puedo dar una respuesta fiable con las fuentes disponibles; consulte a un abogado de extranjería "
                "o a un asesor fiscal." if lang == "es" else
                "I can't give a reliable answer from the available sources; please consult an immigration lawyer "
                "or tax adviser."), "problems": rep.critical, "draft": gen.answer}
        return {"answer": ans, "checks": rep.to_dict(), "retrieval": meta, "latency_s": gen.latency_s,
                "disclaimer": DISCLAIMER}
