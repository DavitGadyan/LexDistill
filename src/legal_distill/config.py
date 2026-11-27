"""Configuration loading. Model IDs come from env vars first, then YAML."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"

load_dotenv(REPO_ROOT / ".env", override=False)


def repo_path(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


@lru_cache(maxsize=None)
def load_yaml(name: str) -> dict[str, Any]:
    path = CONFIG_DIR / name if not str(name).startswith("/") else Path(name)
    if not path.suffix:
        path = path.with_suffix(".yaml")
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def teacher_cfg() -> dict[str, Any]:
    cfg = dict(load_yaml("teacher.yaml")["teacher"])
    env_map = {
        "bulk_model": "TEACHER_MODEL",
        "gold_model": "TEACHER_GOLD_MODEL",
        "fallback_model": "TEACHER_FALLBACK_MODEL",
        "judge_model": "JUDGE_MODEL",
    }
    for key, env in env_map.items():
        if os.getenv(env):
            cfg[key] = os.environ[env]
    return cfg


def dataset_cfg() -> dict[str, Any]:
    return load_yaml("dataset.yaml")["dataset"]


def eval_cfg() -> dict[str, Any]:
    return load_yaml("evaluation.yaml")["evaluation"]


def budget_cfg() -> dict[str, Any]:
    return load_yaml("cost_budget.yaml")


def max_spend_usd(default: float | None = None) -> float:
    if os.getenv("MAX_TEACHER_SPEND_USD"):
        return float(os.environ["MAX_TEACHER_SPEND_USD"])
    if default is not None:
        return default
    return float(budget_cfg()["budget"]["pilot_cap_usd"])


def local_only() -> bool:
    return os.getenv("LOCAL_ONLY", "0").strip() in {"1", "true", "yes"}
