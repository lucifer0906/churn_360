from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import Body, FastAPI, HTTPException
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.api.explain import (
    ExplanationError,
)
from src.api.runtime import current_release, get_explainer_bundle
from src.data.load_and_clean import add_inference_features
from src.data.schema import CustomerFeatures
from src.monitoring.drift import record_prediction_input, record_prediction_outcome


class PredictionResponse(BaseModel):
    prediction: int
    churn_label: Literal["Yes", "No"]
    churn_probability: float
    model_uri: str
    model_version: str
    run_id: str


class ShapFeatureResponse(BaseModel):
    feature: str
    value: str | int | float
    shap_value: float
    impact: Literal["increases_churn", "decreases_churn", "neutral"]


class ExplanationResponse(PredictionResponse):
    base_value: float
    reconstructed_probability: float
    additivity_tolerance: float = 1e-6
    features: list[ShapFeatureResponse]
    top_increasing: list[ShapFeatureResponse]
    top_decreasing: list[ShapFeatureResponse]


app = FastAPI(
    title="Churn360 API",
    version="1.0.0",
    description="Customer churn prediction service with Prometheus monitoring.",
)

Instrumentator(
    should_group_status_codes=False,
    excluded_handlers=["/metrics"],
).instrument(app).expose(app, include_in_schema=False, endpoint="/metrics")


def identity(release):
    info = release.info
    return {
        "model_uri": f"models:/{info['registry']}/{info['version']}",
        "model_version": info["version"],
        "run_id": info["run_id"],
    }


def payloads_to_features(payloads):
    rows = pd.DataFrame([x.model_dump() for x in payloads])
    rows["TotalCharges"] = rows["TotalCharges"].astype(float)
    return add_inference_features(rows)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready():
    return {"status": "ready", **identity(current_release())}


@app.get("/model/info")
def model_info():
    release = current_release()
    return {**release.info, **identity(release)}


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: CustomerFeatures) -> PredictionResponse:
    release = current_release()
    try:
        model = release.model
        features = payloads_to_features([payload])
        prediction = int(model.predict(features)[0])
        probability = float(model.predict_proba(features)[0][1])
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed",
        ) from exc

    record_prediction_input(payload.model_dump())
    record_prediction_outcome("Yes" if prediction == 1 else "No")

    return PredictionResponse(
        prediction=prediction,
        churn_label="Yes" if prediction == 1 else "No",
        churn_probability=probability,
        **identity(release),
    )


@app.post("/explain", response_model=ExplanationResponse)
def explain(payload: CustomerFeatures) -> ExplanationResponse:
    """Explain one prediction with probability-scale SHAP contributions."""
    release = current_release()
    try:
        model = release.model
        features = payloads_to_features([payload])
        probability = float(model.predict_proba(features)[0][1])
        prediction = int(model.predict(features)[0])
        base_value, contributions = get_explainer_bundle(release).explain(features)
        reconstructed_probability = base_value + sum(
            contribution.shap_value for contribution in contributions
        )
        if (
            not all(
                np.isfinite(value) for value in (probability, base_value, reconstructed_probability)
            )
            or abs(reconstructed_probability - probability) > 1e-6
        ):
            raise ExplanationError(
                "SHAP contributions could not be reconciled with the churn probability."
            )
    except ExplanationError as exc:
        status_code = 503 if "background data is unavailable" in str(exc).lower() else 500
        raise HTTPException(
            status_code=status_code,
            detail="SHAP background data is unavailable"
            if status_code == 503
            else "Explanation failed",
        ) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Explanation failed") from exc

    serialized = [contribution.as_dict() for contribution in contributions]
    return ExplanationResponse(
        prediction=prediction,
        churn_label="Yes" if prediction == 1 else "No",
        churn_probability=probability,
        **identity(release),
        base_value=base_value,
        reconstructed_probability=reconstructed_probability,
        features=serialized,
        top_increasing=[item for item in serialized if item["shap_value"] > 1e-12][:5],
        top_decreasing=[item for item in serialized if item["shap_value"] < -1e-12][:5],
    )


@app.post("/predict/batch", response_model=list[PredictionResponse])
def predict_batch(
    payloads: list[CustomerFeatures] = Body(..., min_length=1, max_length=10_000),
) -> list[PredictionResponse]:
    release = current_release()
    try:
        model = release.model
        features = payloads_to_features(payloads)
        predictions = model.predict(features)
        probabilities = model.predict_proba(features)[:, 1]
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Batch prediction failed",
        ) from exc

    responses: list[PredictionResponse] = []
    for payload, prediction, probability in zip(payloads, predictions, probabilities):
        prediction_value = int(prediction)
        churn_label = "Yes" if prediction_value == 1 else "No"
        record_prediction_input(payload.model_dump())
        record_prediction_outcome(churn_label)
        responses.append(
            PredictionResponse(
                prediction=prediction_value,
                churn_label=churn_label,
                churn_probability=float(probability),
                **identity(release),
            )
        )

    return responses
