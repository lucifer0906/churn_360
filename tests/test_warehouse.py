import duckdb
import pandas as pd
import pytest
from src.data.warehouse import ingest
from src.data.schema import EXAMPLE


def test_replay_rejection_and_recovery(tmp_path):
    path = tmp_path / "demo.csv"
    row = {**EXAMPLE, "Churn": "No", "customerID": "a"}
    pd.DataFrame([row]).to_csv(path, index=False)
    assert ingest(path, tmp_path)["inserted"] == 1
    assert ingest(path, tmp_path)["inserted"] == 0
    pd.DataFrame([row, row]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="quarantined"):
        ingest(path, tmp_path)
    assert list(tmp_path.glob("snapshots/*/rejects.csv"))
    pd.DataFrame([{**row, "Churn": "Yes"}]).to_csv(path, index=False)
    assert ingest(path, tmp_path)["churners"] == 1
    with duckdb.connect(str(tmp_path / "customers.duckdb")) as db:
        assert db.execute("select count(*), sum(churned) from customers").fetchone() == (2, 1)
