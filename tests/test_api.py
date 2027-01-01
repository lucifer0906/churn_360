from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.api import main as api
from src.api import runtime
from src.data.schema import EXAMPLE


def bundle(model):
    return runtime.Release(
        model, dict(version="1", registry="churn360-champion", run_id="test"), Path(".")
    )


def test_readiness_is_distinct_from_liveness(monkeypatch, tmp_path):
    monkeypatch.setattr(runtime, "STATE", tmp_path)
    c = TestClient(api.app)
    assert c.get("/health").status_code == 200
    assert c.get("/ready").status_code == 503
    assert c.post("/predict", json=EXAMPLE).status_code == 503


@pytest.mark.parametrize(
    "row",
    [
        {},
        {"tenure": 2},
        {**EXAMPLE, "other": 1},
        {**EXAMPLE, "tenure": 2.3},
        {**EXAMPLE, "InternetService": "No"},
    ],
)
def test_invalid_records(row):
    c = TestClient(api.app)
    assert c.post("/predict", json=row).status_code == 422


from src.api.explain import ExplanationError
from src.train.train import build_preprocessor


class FakeModel:
    def predict(self, features):
        assert "MonthlyChargesPerTenure" in features.columns
        return np.ones(len(features), dtype=int)

    def predict_proba(self, features):
        return np.tile(np.array([[0.2, 0.8]]), (len(features), 1))


def explanation_pipeline() -> tuple[Pipeline, object]:
    rows = []
    target = []
    for index in range(60):
        payload = EXAMPLE.copy()
        high_risk = index % 2 == 1
        payload.update(
            {
                "tenure": 2 + (index % 60) if high_risk else 40 + (index % 30),
                "Contract": "Month-to-month" if high_risk else "Two year",
                "InternetService": "Fiber optic" if high_risk else "DSL",
                "PaymentMethod": "Electronic check" if high_risk else "Credit card (automatic)",
                "MonthlyCharges": 95.0 + (index % 10) if high_risk else 35.0 + (index % 10),
                "TotalCharges": 220.0 + index if high_risk else 2400.0 + index,
            }
        )
        rows.append(payload)
        target.append(int(high_risk))

    features = api.add_inference_features(api.pd.DataFrame(rows))
    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(features)),
            ("model", LogisticRegression(max_iter=500, random_state=42)),
        ]
    )
    pipeline.fit(features, target)
    return pipeline, features


def test_health_returns_service_status() -> None:
    client = TestClient(api.app)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_returns_churn_response_with_mocked_model(monkeypatch) -> None:
    monkeypatch.setattr(api, "current_release", lambda: bundle(FakeModel()))
    client = TestClient(api.app)

    response = client.post("/predict", json=EXAMPLE)

    assert response.status_code == 200
    assert response.json() == {
        "prediction": 1,
        "churn_label": "Yes",
        "churn_probability": 0.8,
        "model_uri": "models:/churn360-champion/1",
        "model_version": "1",
        "run_id": "test",
    }


def test_batch_predicts_all_customers_with_one_model_load(monkeypatch) -> None:
    client = TestClient(api.app)
    load_calls = 0

    def fake_load_model():
        nonlocal load_calls
        load_calls += 1
        return FakeModel()

    monkeypatch.setattr(api, "current_release", lambda: bundle(fake_load_model()))
    response = client.post(
        "/predict/batch", json=[EXAMPLE, {**EXAMPLE, "tenure": 60, "Contract": "Two year"}]
    )

    assert response.status_code == 200
    assert load_calls == 1
    assert len(response.json()) == 2
    assert all(item["churn_probability"] == 0.8 for item in response.json())


def test_batch_rejects_empty_or_invalid_customer_records() -> None:
    client = TestClient(api.app)

    assert client.post("/predict/batch", json=[]).status_code == 422
    assert client.post("/predict/batch", json=[{"tenure": 99}]).status_code == 422


def test_explain_returns_probability_scale_shap_contributions(monkeypatch) -> None:
    pipeline, background = explanation_pipeline()
    api.get_explainer_bundle.cache_clear()
    monkeypatch.setattr(api, "current_release", lambda: bundle(pipeline))
    monkeypatch.setattr(runtime.pd, "read_csv", lambda path: background.iloc[:50])
    client = TestClient(api.app)

    response = client.post(
        "/explain",
        json={**EXAMPLE, "tenure": 3, "Contract": "Month-to-month", "MonthlyCharges": 105.0},
    )

    assert response.status_code == 200
    body = response.json()
    assert {"Contract", "tenure", "MonthlyCharges"}.issubset(
        {item["feature"] for item in body["features"]}
    )
    assert all(
        item["impact"]
        == (
            "increases_churn"
            if item["shap_value"] > 1e-12
            else "decreases_churn"
            if item["shap_value"] < -1e-12
            else "neutral"
        )
        for item in body["features"]
    )
    assert np.isclose(
        body["base_value"] + sum(item["shap_value"] for item in body["features"]),
        body["churn_probability"],
        atol=body["additivity_tolerance"],
    )
    api.get_explainer_bundle.cache_clear()


def test_explain_rejects_invalid_customer_payload() -> None:
    client = TestClient(api.app)
    assert client.post("/explain", json={"tenure": 99}).status_code == 422


def test_explain_reports_missing_background_data(monkeypatch) -> None:
    api.get_explainer_bundle.cache_clear()
    monkeypatch.setattr(api, "current_release", lambda: bundle(FakeModel()))
    monkeypatch.setattr(
        api,
        "get_explainer_bundle",
        lambda release: (_ for _ in ()).throw(
            ExplanationError("SHAP background data is unavailable. Restore DVC data.")
        ),
    )
    response = TestClient(api.app).post("/explain", json=EXAMPLE)

    assert response.status_code == 503
    assert "background data is unavailable" in response.json()["detail"].lower()


def test_explain_handles_non_finite_shap_values(monkeypatch) -> None:
    class NonFiniteBundle:
        def explain(self, features):
            return float("nan"), []

    monkeypatch.setattr(api, "current_release", lambda: bundle(FakeModel()))
    monkeypatch.setattr(api, "get_explainer_bundle", lambda release: NonFiniteBundle())
    response = TestClient(api.app).post("/explain", json=EXAMPLE)

    assert response.status_code == 500
    assert "failed" in response.json()["detail"].lower()


def test_explain_handles_shap_runtime_errors(monkeypatch) -> None:
    monkeypatch.setattr(api, "current_release", lambda: bundle(FakeModel()))
    monkeypatch.setattr(
        api,
        "get_explainer_bundle",
        lambda release: (_ for _ in ()).throw(ExplanationError("SHAP computation failed.")),
    )
    response = TestClient(api.app).post("/explain", json=EXAMPLE)

    assert response.status_code == 500
    assert "explanation failed" in response.json()["detail"].lower()
