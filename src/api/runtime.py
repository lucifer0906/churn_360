"""Keep each request on one immutable release, including its explanation."""

import json
import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from fastapi import HTTPException

from src.api.explain import ExplanationError, create_probability_explainer
from src.config import STATE
from src.data.model_contract import verify_model


@dataclass(frozen=True, eq=False)
class Release:
    model: object
    info: dict
    path: Path


@lru_cache(maxsize=1)
def load_release(rid):
    folder = STATE / rid
    info = json.loads((folder / "info.json").read_text())
    if info["run_id"] != rid:
        raise ValueError("Release mismatch")
    model = joblib.load(folder / "model.joblib")
    verify_model(model)
    return Release(model, info, folder)


def current_release():
    try:
        return load_release(json.loads((STATE / "active.json").read_text())["run_id"])
    except Exception as exc:
        logging.warning("Model unavailable (%s)", type(exc).__name__)
        raise HTTPException(503, "Model unavailable. Run python scripts/bootstrap.py.") from exc


@lru_cache(maxsize=1)
def get_explainer_bundle(release):
    try:
        background = pd.read_csv(release.path / "background.csv")
    except FileNotFoundError as exc:
        raise ExplanationError("SHAP background data is unavailable.") from exc
    return create_probability_explainer(release.model, background)
