from src.analytics.report import population, analyze, summary
from src.data.warehouse import ingest
from src.data.schema import EXAMPLE
import pandas as pd


def test_snapshot_denominators(tmp_path):
    rows = [
        {**EXAMPLE, "customerID": str(i), "Churn": "Yes" if i % 3 == 0 else "No"} for i in range(12)
    ]
    path = tmp_path / "test.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    ingest(path, tmp_path)
    data = population(tmp_path)
    assert summary(data)["churners"] == 4
    tables = analyze(data)
    assert tables["contracts"].customers.sum() == 12
    assert tables["priorities"].cumulative_share.iloc[-1] == 1
