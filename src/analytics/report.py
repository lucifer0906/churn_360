"""Produce independently reproducible business tables and association checks."""

import json
import duckdb
import pandas as pd
import numpy as np
from scipy.stats import chi2_contingency, binomtest
from src.config import PROJECT_ROOT, STATE


def population(root=STATE, snapshot=None):
    with duckdb.connect(str(root / "customers.duckdb"), read_only=True) as db:
        if snapshot is None:
            snapshot = db.execute(
                "select snapshot_id from snapshots order by loaded_at desc limit 1"
            ).fetchone()[0]
        data = db.execute(
            "select * from customers where snapshot_id=? order by customerID", [snapshot]
        ).df()
        if data.empty:
            raise ValueError("Unknown snapshot")
        return data


def analyze(data):
    with duckdb.connect() as db:
        db.register("population", data)
        tables = {
            p.stem: db.execute(p.read_text()).df()
            for p in sorted((PROJECT_ROOT / "sql").glob("*.sql"))
        }
    rows = []
    for column in [
        "Contract",
        "tenure_band",
        "InternetService",
        "PaymentMethod",
        "gender",
        "SeniorCitizen",
    ]:
        tab = pd.crosstab(data[column], data.churned)
        stat, p, _, expected = chi2_contingency(tab, correction=False)
        rows.append(
            {
                "variable": column,
                "chi2": stat,
                "p_adjusted": min(p * 6, 1.0),
                "cramers_v": np.sqrt(stat / len(data)),
                "min_expected": expected.min(),
            }
        )
    tables["associations"] = pd.DataFrame(rows).sort_values("cramers_v", ascending=False)
    return tables


def summary(data):
    count = len(data)
    churn = int(data.churned.sum())
    ci = binomtest(churn, count).proportion_ci(method="wilson")
    return dict(
        snapshot=data.snapshot_id.iloc[0],
        customers=count,
        churners=churn,
        observed=churn / count,
        interval=[ci.low, ci.high],
        monthly_charges=data.MonthlyCharges.sum(),
        churner_bills=data.loc[data.churned == 1, "MonthlyCharges"].sum(),
    )


def main():
    data = population()
    dest = PROJECT_ROOT / "reports" / "analytics"
    dest.mkdir(exist_ok=True, parents=True)
    (dest / "summary.json").write_text(json.dumps(summary(data), indent=2))
    for name, table in analyze(data).items():
        table.to_csv(dest / f"{name}.csv", index=False, float_format="%.8g")
        print(name, table.head(2).to_string(index=False))


if __name__ == "__main__":
    main()
