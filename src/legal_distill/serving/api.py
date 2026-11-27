"""Local inference API. Research prototype — not legal or tax advice."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Literal

import yaml
from fastapi import FastAPI
from pydantic import BaseModel

from .. import DISCLAIMER
from ..config import repo_path
from ..data.schemas import TASK_TYPES

app = FastAPI(title="LexDistill local API", description=DISCLAIMER)


class AskRequest(BaseModel):
    question: str
    scenario: str = ""
    task_type: Literal[tuple(TASK_TYPES)] = "statute_qa"  # type: ignore[valid-type]
    language: Literal["es", "en"] | None = None


@lru_cache(maxsize=1)
def agent():
    from .agent import Agent
    from .inference import HFBackend

    s = yaml.safe_load(repo_path("configs/student_qwen3_4b.yaml").read_text())["student"]
    return Agent(HFBackend(s["model_id"], adapter=os.getenv("LEXDISTILL_ADAPTER")))


@app.get("/health")
def health():
    return {"ok": True, "disclaimer": DISCLAIMER}


@app.get("/tasks")
def tasks():
    return {"task_types": TASK_TYPES}


@app.post("/ask")
def ask(req: AskRequest):
    return agent().ask(req.question, req.scenario, req.task_type, req.language)
