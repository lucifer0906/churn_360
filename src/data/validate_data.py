from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from pydantic import ValidationError

from src.data.load_and_clean import TARGET_COLUMN, load_raw_data
from src.data.schema import FEATURE_COLUMNS, CustomerFeatures

REQUIRED_COLUMNS = {"customerID", TARGET_COLUMN, *FEATURE_COLUMNS}
REPORT_PATH = PROJECT_ROOT / "reports" / "data_validation.json"


def validate(data):
    missing = sorted(REQUIRED_COLUMNS - set(data))
    unexpected = sorted(set(data) - REQUIRED_COLUMNS)
    errors = {}
    if not missing:
        duplicates = data.customerID.duplicated(keep=False)
        for i, row in enumerate(data.to_dict("records")):
            key = row.pop("customerID")
            label = row.pop(TARGET_COLUMN)
            if pd.isna(key) or not str(key).strip() or duplicates.iloc[i]:
                errors[i] = "Missing or duplicate customer ID"
            elif label not in ("Yes", "No"):
                errors[i] = "Invalid or missing Churn"
            else:
                if pd.isna(row["TotalCharges"]) or not str(row["TotalCharges"]).strip():
                    row["TotalCharges"] = None
                try:
                    CustomerFeatures.model_validate(row)
                except ValidationError as exc:
                    issue = exc.errors(include_input=False)[0]
                    errors[i] = str(issue["loc"]) + ": " + issue["msg"]
    return {
        "row_count": len(data),
        "missing_columns": missing,
        "unexpected_columns": unexpected,
        "errors": errors,
        "passed": bool(len(data) and not (missing or unexpected or errors)),
    }


def main():
    checks = validate(load_raw_data())
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(checks, indent=2))
    if not checks["passed"]:
        raise ValueError("Data validation failed. See reports/data_validation.json")


if __name__ == "__main__":
    main()
