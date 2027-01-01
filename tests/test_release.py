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
        data=SimpleNamespace(
            tags={"dataset": "demo"}, params={"model_type": "demo"}, metrics=metrics
        ),
    )
    with pytest.raises(ValueError):
        check_candidate(dict(**metrics, run_id="new", model="demo", dataset="demo"), run)


def test_quality_fails_closed():
    row = {**EXAMPLE, "customerID": "A", "Churn": "Yes"}
    assert validate(pd.DataFrame([row]))["passed"]
    assert not validate(pd.DataFrame([row, row]))["passed"]
    assert not validate(pd.DataFrame([{**row, "Churn": None}]))["passed"]
    assert not validate(pd.DataFrame([EXAMPLE]))["passed"]


def test_failed_promotion_preserves_previous(tmp_path, monkeypatch):
    from src.train import release

    previous = '{"run_id":"ok","version":"1"}'
    (tmp_path / "active.json").write_text(previous)
    metrics = dict.fromkeys(("f1", "accuracy", "precision", "recall", "roc_auc"), 0.59)
    run = SimpleNamespace(
        info=SimpleNamespace(run_id="new", status="FINISHED"),
        data=SimpleNamespace(
            tags={"dataset": "demo"}, params={"model_type": "demo"}, metrics=metrics
        ),
    )
    client = SimpleNamespace(get_run=lambda rid: run)
    monkeypatch.setattr(release.mlflow.tracking, "MlflowClient", lambda: client)
    with pytest.raises(ValueError, match="threshold"):
        release.promote(dict(**metrics, run_id="new", model="demo", dataset="demo"), root=tmp_path)
    assert (tmp_path / "active.json").read_text() == previous


def test_reject_stale_dataset_and_same_split_regression(tmp_path, monkeypatch):
    import json
    from src.train import release

    (tmp_path / "active.json").write_text('{"run_id":"old","version":"1"}')
    (tmp_path / "old").mkdir()
    (tmp_path / "old/info.json").write_text(
        json.dumps(dict(registry="demo", dataset="data", seed=42, f1=0.7))
    )
    metrics = dict.fromkeys(("f1", "accuracy", "precision", "recall", "roc_auc"), 0.65)
    run = SimpleNamespace(
        info=SimpleNamespace(run_id="new", status="FINISHED"),
        data=SimpleNamespace(
            tags={"dataset": "data"}, params={"model_type": "demo"}, metrics=metrics
        ),
    )
    candidate = dict(**metrics, run_id="new", model="demo", dataset="other")
    client = SimpleNamespace(get_run=lambda rid: run)
    monkeypatch.setattr(release.mlflow.tracking, "MlflowClient", lambda: client)
    with pytest.raises(ValueError, match="dataset"):
        release.promote(candidate, registry="demo", root=tmp_path)
    candidate["dataset"] = "data"
    with pytest.raises(ValueError, match="regression"):
        release.promote(candidate, registry="demo", root=tmp_path)
    assert json.loads((tmp_path / "active.json").read_text())["run_id"] == "old"
