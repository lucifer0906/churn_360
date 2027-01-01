"""Promote only a checked MLflow run. Publish an immutable bundle for offline serving."""

import json
import math
import os
import shutil
import tempfile
from pathlib import Path

import joblib
import mlflow

from src.config import DEFAULT_MODEL_NAME, STATE
from src.data.model_contract import verify_model


def check_candidate(best, run, minimum=0.60):
    if not best.get("run_id") or run.info.run_id != best["run_id"] or run.info.status != "FINISHED":
        raise ValueError("Candidate run is unavailable or incomplete")
    if not best.get("dataset") or best["dataset"] != run.data.tags.get("dataset"):
        raise ValueError("Unknown or mismatched dataset")
    if run.data.params["model_type"] != best["model"]:
        raise ValueError("Wrong candidate model")
    for name in ("f1", "accuracy", "precision", "recall", "roc_auc"):
        value = float(run.data.metrics[name])
        if not 0 <= value <= 1 or not math.isclose(value, float(best[name]), abs_tol=1e-9):
            raise ValueError(f"Invalid or mismatched metric {name}")
    if run.data.metrics["f1"] < minimum:
        raise ValueError("Candidate F1 is below promotion threshold")


def activate(client, info, root=STATE):
    current = root / "active.json"
    old = json.loads(current.read_text()) if current.exists() else {}
    version = str(info["version"])
    if old.get("version") == version and old.get("run_id") == info["run_id"]:
        previous = old.get("previous")
    else:
        previous = old.get("run_id")
    with tempfile.NamedTemporaryFile("w", dir=root, delete=False) as fp:
        json.dump({"version": version, "run_id": info["run_id"], "previous": previous}, fp)
    try:
        client.set_registered_model_alias(info["registry"], "champion", version)
        os.replace(fp.name, current)
    except Exception:
        Path(fp.name).unlink(missing_ok=True)
        if old and old.get("version") != version:
            client.set_registered_model_alias(info["registry"], "champion", old["version"])
        raise


def promote(best, registry=DEFAULT_MODEL_NAME, root=STATE):
    client = mlflow.tracking.MlflowClient()
    run = client.get_run(best["run_id"])
    check_candidate(best, run)
    active = root / "active.json"
    if active.exists():
        current = json.loads(active.read_text())
        incumbent = json.loads((root / current["run_id"] / "info.json").read_text())
        if incumbent["registry"] != registry:
            raise ValueError("Use a separate CHURN360_HOME for each registry")
        if (
            incumbent["dataset"] == best["dataset"]
            and incumbent["seed"] == 42
            and float(best["f1"]) + 1e-9 < incumbent["f1"]
        ):
            raise ValueError("F1 regression on the same validation split")
    rid = run.info.run_id
    root.mkdir(exist_ok=True, parents=True)
    dest = root / rid
    if dest.exists():
        info = json.loads((dest / "info.json").read_text())
        if info["run_id"] != rid or info["dataset"] != best["dataset"]:
            raise ValueError("Release metadata mismatch")
        if info["registry"] != registry:
            raise ValueError("Release belongs to another registry")
        verify_model(joblib.load(dest / "model.joblib"))
    else:
        model = mlflow.sklearn.load_model(f"runs:/{rid}/model")
        verify_model(model)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            stage = Path(tmp) / "release"
            stage.mkdir()
            for name in ("background.csv", "baseline.json"):
                shutil.copyfile(client.download_artifacts(rid, name), stage / name)
            joblib.dump(model, stage / "model.joblib", compress=3)
            registered = mlflow.register_model(f"runs:/{rid}/model", registry)
            info = {
                **best,
                "registry": registry,
                "version": str(registered.version),
                "dataset": run.data.tags["dataset"],
                "git_sha": run.data.tags["source_commit"],
                "seed": 42,
            }
            (stage / "info.json").write_text(json.dumps(info, indent=2))
            stage.rename(dest)
    activate(client, info, root)
    return info


def rollback(root=STATE):
    rid = json.loads((root / "active.json").read_text()).get("previous")
    if not rid:
        raise ValueError("No previous release")
    info = json.loads((root / rid / "info.json").read_text())
    verify_model(joblib.load(root / rid / "model.joblib"))
    activate(mlflow.tracking.MlflowClient(), info, root)
    return info
