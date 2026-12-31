from types import SimpleNamespace
import pandas as pd
import pytest
from src.train.release import check_candidate
from src.data.validate_data import validate
from src.data.schema import EXAMPLE


@pytest.mark.parametrize("metric", [0.5, float("nan"), float("inf")])
def test_gate_rejects_bad_runs(metric):
    metrics = dict.fromkeys(("f1", "accuracy", "precision", "recall", "roc_auc"), metric)
    run = SimpleNamespace(
        info=SimpleNamespace(run_id="new", status="FINISHED"),
        data=SimpleNamespace(params={"model_type": "demo"}, metrics=metrics),
    )
    with pytest.raises(ValueError):
        check_candidate(dict(**metrics, run_id="new", model="demo"), run)


def test_quality_fails_closed():
    row = {**EXAMPLE, "customerID": "A", "Churn": "Yes"}
    assert validate(pd.DataFrame([row]))["passed"]
    assert not validate(pd.DataFrame([row, row]))["passed"]
    assert not validate(pd.DataFrame([{**row, "Churn": None}]))["passed"]
    assert not validate(pd.DataFrame([EXAMPLE]))["passed"]
