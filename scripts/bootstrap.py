"""Prepare a verified local demo. Never silently replace an existing source file."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import STATE
from src.data.load_and_clean import DEFAULT_DATA_PATHS, load_clean_featured_data
from src.data.validate_data import validate
from src.train.train import train_all_models
import pandas as pd

URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
DIGEST = "88be4b93fbe0cc83421af1c503794c97c342eca914c1576db7c276e61d61358a"


def ensure_data():
    path = next((p for p in DEFAULT_DATA_PATHS if p.exists()), DEFAULT_DATA_PATHS[-1])
    if path.exists():
        contents = path.read_bytes()
    else:
        with urlopen(URL, timeout=40) as response:
            contents = response.read()
    normalized = contents.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    if hashlib.sha256(normalized).hexdigest() != DIGEST:
        raise ValueError(f"Expected the IBM demo dataset. Check {path} or {URL}.")
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(normalized)
    data = pd.read_csv(path)
    if not validate(data)["passed"]:
        raise ValueError("Invalid source data")
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12):
        raise SystemExit("Use Python 3.12")
    path = ensure_data()
    from src.data.warehouse import ingest

    print(ingest(path))
    from src.api.runtime import current_release

    if not args.rebuild and (STATE / "active.json").exists():
        release = current_release()
        dataset = load_clean_featured_data(path)
        expected = hashlib.sha256(dataset.to_csv(index=False).encode()).hexdigest()
        if release.info["dataset"] == expected and all(
            (release.path / name).exists() for name in ("background.csv", "baseline.json")
        ):
            print("Reusing verified model", release.info["run_id"])
            return
    results = train_all_models(path, results_path=STATE / "training_results.csv")
    (STATE / "best_model.json").write_text(json.dumps(results.iloc[0].to_dict(), indent=2))
    print("Ready", current_release().info)


if __name__ == "__main__":
    main()
