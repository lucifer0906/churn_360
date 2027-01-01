from __future__ import annotations

from io import BytesIO

import pandas as pd


from src.data.schema import FEATURE_COLUMNS, ALLOWED_VALUES as ALLOWED_VALUES, CustomerFeatures
from pydantic import ValidationError

ALLOWED_METADATA_COLUMNS = {"customerID", "Churn"}


def read_uploaded_csv(uploaded_file: BytesIO) -> pd.DataFrame:
    try:
        return pd.read_csv(uploaded_file, keep_default_na=False, dtype={"customerID": str})
    except Exception as exc:
        raise ValueError(f"Could not read the CSV file: {exc}") from exc


def prepare_batch_records(data: pd.DataFrame) -> pd.DataFrame:
    missing = [column for column in FEATURE_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError("Missing required customer columns: " + ", ".join(missing))

    unexpected = set(data.columns) - set(FEATURE_COLUMNS) - ALLOWED_METADATA_COLUMNS
    if unexpected:
        raise ValueError("Unexpected CSV columns: " + ", ".join(sorted(unexpected)))
    if data.empty:
        raise ValueError("The CSV contains no customer rows.")
    if len(data) > 10_000:
        raise ValueError("Batch scoring supports at most 10,000 customers.")

    rows = []
    for index, row in enumerate(data[FEATURE_COLUMNS].to_dict("records"), 2):
        if pd.isna(row["TotalCharges"]) or not str(row["TotalCharges"]).strip():
            row["TotalCharges"] = None
        try:
            rows.append(CustomerFeatures.model_validate(row).model_dump())
        except ValidationError as error:
            problem = error.errors(include_input=False)[0]
            raise ValueError(
                f"Row {index} {' '.join(map(str, problem['loc']))}: {problem['msg']}"
            ) from error
    return pd.DataFrame(rows, dtype=object)


def risk_band(probability: float) -> str:
    if probability < 0.30:
        return "Low"
    if probability < 0.60:
        return "Medium"
    return "High"


def build_scored_csv(original: pd.DataFrame, predictions: list[dict]) -> pd.DataFrame:
    if len(original) != len(predictions):
        raise ValueError("The API response count does not match the uploaded customer count.")

    scored = original.copy()
    for field in ("run_id", "model_version"):
        if field in predictions[0]:
            scored[field] = [item[field] for item in predictions]
    scored["prediction"] = [item["prediction"] for item in predictions]
    scored["churn_label"] = [item["churn_label"] for item in predictions]
    scored["churn_probability"] = [item["churn_probability"] for item in predictions]
    scored["risk_band"] = [risk_band(float(value)) for value in scored["churn_probability"]]
    return scored.sort_values("churn_probability", ascending=False).reset_index(drop=True)


def scenario(budget, cost, eligible, effect, margin, capacity):
    contacts = min(budget // cost, eligible, capacity)
    spend = contacts * cost
    retained = contacts * effect
    return dict(contacts=contacts, spend=spend, retained=retained, net=retained * margin - spend)


def bind_batch(state, fingerprint):
    """Invalidate the prior export even when the new file fails validation."""
    if state.get("fingerprint") != fingerprint:
        state.pop("batch_results", None)
        state["fingerprint"] = fingerprint
