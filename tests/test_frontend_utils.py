from __future__ import annotations

import pandas as pd
import pytest
import requests

from frontend import app
from frontend.utils import FEATURE_COLUMNS, build_scored_csv, prepare_batch_records


def valid_customer_row() -> dict[str, object]:
    return {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 55.0,
        "TotalCharges": " ",
        "customerID": "A-001",
        "Churn": "No",
    }


def test_prepare_batch_records_preserves_blank_total_charges_and_rejects_missing_columns() -> None:
    first = valid_customer_row()
    second = {**valid_customer_row(), "customerID": "A-002", "TotalCharges": "120.0"}
    records = prepare_batch_records(pd.DataFrame([first, second]))

    assert list(records.columns) == FEATURE_COLUMNS
    assert records.loc[0, "TotalCharges"] is None

    with pytest.raises(ValueError, match="Missing required"):
        prepare_batch_records(pd.DataFrame([{"gender": "Female"}]))


def test_build_scored_csv_preserves_metadata_and_sorts_for_download() -> None:
    data = pd.DataFrame([valid_customer_row(), {**valid_customer_row(), "customerID": "A-002"}])
    scored = build_scored_csv(
        data,
        [
            {"prediction": 0, "churn_label": "No", "churn_probability": 0.12},
            {"prediction": 1, "churn_label": "Yes", "churn_probability": 0.82},
        ],
    )

    assert scored.loc[0, "customerID"] == "A-002"
    assert scored.loc[0, "risk_band"] == "High"
    assert "Churn" in scored.columns


def test_frontend_request_boundary_surfaces_connection_failure(monkeypatch) -> None:
    def unavailable(*args, **kwargs):
        raise requests.ConnectionError("backend unavailable")

    monkeypatch.setattr(app.requests, "post", unavailable)

    with pytest.raises(requests.ConnectionError, match="backend unavailable"):
        app.call_api("/predict", valid_customer_row())


def test_campaign_constraints():
    from frontend.utils import scenario

    assert scenario(20, 5, 5, 0.1, 100, 10) == dict(contacts=4, spend=20, retained=0.4, net=20)
    assert scenario(0, 5, 100, 0.1, 100, 10)["net"] == 0


def test_bad_input_is_rejected():
    for col, value in [("tenure", 1.5), ("TotalCharges", "oops"), ("MonthlyCharges", float("inf"))]:
        with pytest.raises(ValueError, match="Row 2"):
            prepare_batch_records(pd.DataFrame([{**valid_customer_row(), col: value}]))


def test_changing_source_clears_export():
    from frontend.utils import bind_batch

    state = {"fingerprint": "A", "batch_results": "old file"}
    bind_batch(state, "A")
    assert state["batch_results"] == "old file"
    bind_batch(state, "B")
    assert "batch_results" not in state


def test_changing_preset_resets_checkbox_and_explanation(monkeypatch):
    state = dict(
        senior_checkbox=True, last_prediction=1, last_prediction_payload={}, last_explanation={}
    )
    monkeypatch.setattr(app.st, "session_state", state)
    app.set_customer(app.LOYAL_CUSTOMER)
    assert state["senior_checkbox"] is False
    assert not any(key.startswith("last_") for key in state)
