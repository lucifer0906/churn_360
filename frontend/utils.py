from __future__ import annotations

from io import BytesIO

import pandas as pd


FEATURE_COLUMNS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]

ALLOWED_VALUES = {
    "gender": {"Female", "Male"},
    "Partner": {"Yes", "No"},
    "Dependents": {"Yes", "No"},
    "PhoneService": {"Yes", "No"},
    "MultipleLines": {"No phone service", "No", "Yes"},
    "InternetService": {"DSL", "Fiber optic", "No"},
    "OnlineSecurity": {"No internet service", "No", "Yes"},
    "OnlineBackup": {"No internet service", "No", "Yes"},
    "DeviceProtection": {"No internet service", "No", "Yes"},
    "TechSupport": {"No internet service", "No", "Yes"},
    "StreamingTV": {"No internet service", "No", "Yes"},
    "StreamingMovies": {"No internet service", "No", "Yes"},
    "Contract": {"Month-to-month", "One year", "Two year"},
    "PaperlessBilling": {"Yes", "No"},
    "PaymentMethod": {
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    },
}

NUMERIC_COLUMNS = ("SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges")
ALLOWED_METADATA_COLUMNS = {"customerID", "Churn"}


def read_uploaded_csv(uploaded_file: BytesIO) -> pd.DataFrame:
    try:
        return pd.read_csv(uploaded_file)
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

    records = data.loc[:, FEATURE_COLUMNS].copy()
    for column in NUMERIC_COLUMNS:
        records[column] = pd.to_numeric(records[column], errors="coerce")

    missing_total_charges = records["TotalCharges"].isna()
    if missing_total_charges.any():
        median_total_charges = records["TotalCharges"].median()
        if pd.isna(median_total_charges):
            raise ValueError("TotalCharges is blank for every row, so its median cannot be calculated.")
        records.loc[missing_total_charges, "TotalCharges"] = median_total_charges

    missing_values = records.isna().any()
    incomplete = missing_values[missing_values].index.tolist()
    if incomplete:
        raise ValueError("Missing or invalid values in: " + ", ".join(incomplete))

    if not records["SeniorCitizen"].isin([0, 1]).all():
        raise ValueError("SeniorCitizen must contain only 0 or 1.")
    if not records["tenure"].between(0, 72).all():
        raise ValueError("tenure must be between 0 and 72 months.")
    if (records[["MonthlyCharges", "TotalCharges"]] < 0).any().any():
        raise ValueError("MonthlyCharges and TotalCharges cannot be negative.")

    for column, allowed_values in ALLOWED_VALUES.items():
        invalid = set(records[column].astype(str).str.strip()) - allowed_values
        if invalid:
            values = ", ".join(sorted(invalid))
            raise ValueError(f"Invalid value(s) for {column}: {values}")
        records[column] = records[column].astype(str).str.strip()

    records["SeniorCitizen"] = records["SeniorCitizen"].astype(int)
    records["tenure"] = records["tenure"].astype(int)
    return records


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
    scored["prediction"] = [item["prediction"] for item in predictions]
    scored["churn_label"] = [item["churn_label"] for item in predictions]
    scored["churn_probability"] = [item["churn_probability"] for item in predictions]
    scored["risk_band"] = [risk_band(float(value)) for value in scored["churn_probability"]]
    return scored.sort_values("churn_probability", ascending=False).reset_index(drop=True)
