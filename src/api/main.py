from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path
from typing import Literal

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from fastapi import Body, FastAPI, HTTPException
from pydantic import BaseModel, Field
from prometheus_fastapi_instrumentator import Instrumentator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DEFAULT_MODEL_NAME, DEFAULT_TRACKING_URI
from src.api.explain import (
    ExplanationError,
    create_probability_explainer,
)
from src.data.load_and_clean import add_inference_features
from src.data.load_and_clean import (
    RANDOM_STATE,
    load_clean_featured_data,
    split_features_target,
)
from src.monitoring.drift import record_prediction_input, record_prediction_outcome


MODEL_ALIAS = "champion"
MODEL_URI = f"models:/{DEFAULT_MODEL_NAME}@{MODEL_ALIAS}"

BinaryYesNoType = Literal["Yes", "No"]
GenderType = Literal["Female", "Male"]
InternetServiceType = Literal["DSL", "Fiber optic", "No"]
ContractType = Literal["Month-to-month", "One year", "Two year"]
PaymentMethodType = Literal[
    "Electronic check",
    "Mailed check",
    "Bank transfer (automatic)",
    "Credit card (automatic)",
]


class CustomerFeatures(BaseModel):
    gender: GenderType = "Female"
    SeniorCitizen: int = Field(default=0, ge=0, le=1)
    Partner: BinaryYesNoType = "Yes"
    Dependents: BinaryYesNoType = "No"
    tenure: int = Field(default=12, ge=0, le=72)
    PhoneService: BinaryYesNoType = "Yes"
    MultipleLines: Literal["No phone service", "No", "Yes"] = "No"
    InternetService: InternetServiceType = "Fiber optic"
    OnlineSecurity: Literal["No internet service", "No", "Yes"] = "No"
    OnlineBackup: Literal["No internet service", "No", "Yes"] = "No"
    DeviceProtection: Literal["No internet service", "No", "Yes"] = "No"
    TechSupport: Literal["No internet service", "No", "Yes"] = "No"
    StreamingTV: Literal["No internet service", "No", "Yes"] = "No"
    StreamingMovies: Literal["No internet service", "No", "Yes"] = "No"
    Contract: ContractType = "Month-to-month"
    PaperlessBilling: BinaryYesNoType = "Yes"
    PaymentMethod: PaymentMethodType = "Electronic check"
    MonthlyCharges: float = Field(default=70.35, ge=0)
    TotalCharges: float = Field(default=845.5, ge=0)

    model_config = {
        "json_schema_extra": {
            "example": {
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 12,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "Yes",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "Yes",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 70.35,
                "TotalCharges": 845.5,
            }
        }
    }


class PredictionResponse(BaseModel):
    prediction: int
    churn_label: Literal["Yes", "No"]
    churn_probability: float
    model_uri: str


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
    version="0.7.0",
    description="Customer churn prediction service with Prometheus monitoring.",
)

Instrumentator(
    should_group_status_codes=False,
    excluded_handlers=["/metrics"],
).instrument(app).expose(app, include_in_schema=False, endpoint="/metrics")


@lru_cache(maxsize=1)
def load_model():
    mlflow.set_tracking_uri(DEFAULT_TRACKING_URI)
    return mlflow.sklearn.load_model(MODEL_URI)


def payload_to_features(payload: CustomerFeatures) -> pd.DataFrame:
    row = payload.model_dump()
    features = pd.DataFrame([row])
    return add_inference_features(features)


def payloads_to_features(payloads: list[CustomerFeatures]) -> pd.DataFrame:
    rows = [payload.model_dump() for payload in payloads]
    return add_inference_features(pd.DataFrame(rows))


def load_background_features() -> pd.DataFrame:
    """Return a fixed, representative training sample for local SHAP explanations."""
    try:
        dataset = load_clean_featured_data()
    except FileNotFoundError as exc:
        raise ExplanationError(
            "SHAP background data is unavailable. Restore the DVC-tracked training data "
            "before requesting explanations."
        ) from exc

    features, _ = split_features_target(dataset)
    if features.empty:
        raise ExplanationError("SHAP background data is empty.")
    return features.sample(n=min(50, len(features)), random_state=RANDOM_STATE)


@lru_cache(maxsize=1)
def get_explainer_bundle():
    """Create the SHAP explainer once; normal prediction requests do not use it."""
    return create_probability_explainer(load_model(), load_background_features())


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model_uri": MODEL_URI}


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: CustomerFeatures) -> PredictionResponse:
    try:
        model = load_model()
        features = payload_to_features(payload)
        prediction = int(model.predict(features)[0])
        probability = float(model.predict_proba(features)[0][1])
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {exc}",
        ) from exc

    record_prediction_input(payload.model_dump())
    record_prediction_outcome("Yes" if prediction == 1 else "No")

    return PredictionResponse(
        prediction=prediction,
        churn_label="Yes" if prediction == 1 else "No",
        churn_probability=probability,
        model_uri=MODEL_URI,
    )


@app.post("/explain", response_model=ExplanationResponse)
def explain(payload: CustomerFeatures) -> ExplanationResponse:
    """Explain one prediction with probability-scale SHAP contributions."""
    try:
        model = load_model()
        features = payload_to_features(payload)
        probability = float(model.predict_proba(features)[0][1])
        prediction = int(model.predict(features)[0])
        base_value, contributions = get_explainer_bundle().explain(features)
        reconstructed_probability = base_value + sum(
            contribution.shap_value for contribution in contributions
        )
        if not all(
            np.isfinite(value)
            for value in (probability, base_value, reconstructed_probability)
        ) or abs(reconstructed_probability - probability) > 1e-6:
            raise ExplanationError(
                "SHAP contributions could not be reconciled with the churn probability."
            )
    except ExplanationError as exc:
        status_code = 503 if "background data is unavailable" in str(exc).lower() else 500
        raise HTTPException(status_code=status_code, detail=f"Explanation failed: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Explanation failed: {exc}") from exc

    serialized = [contribution.as_dict() for contribution in contributions]
    return ExplanationResponse(
        prediction=prediction,
        churn_label="Yes" if prediction == 1 else "No",
        churn_probability=probability,
        model_uri=MODEL_URI,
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
    try:
        model = load_model()
        features = payloads_to_features(payloads)
        predictions = model.predict(features)
        probabilities = model.predict_proba(features)[:, 1]
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Batch prediction failed: {exc}",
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
                model_uri=MODEL_URI,
            )
        )

    return responses
