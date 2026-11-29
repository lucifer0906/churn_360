from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


def find_project_root() -> Path:
    """Locate the copied project source locally or in SageMaker script mode."""
    candidates = [Path.cwd(), *Path(__file__).resolve().parents]
    for candidate in candidates:
        if (candidate / "src" / "train" / "train.py").exists():
            return candidate
    raise RuntimeError("Could not locate the project src directory.")


PROJECT_ROOT = find_project_root()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.load_and_clean import RANDOM_STATE, load_clean_featured_data, split_features_target
from src.train.train import build_models, build_preprocessor, evaluate_model


def find_training_csv(input_dir: Path) -> Path:
    csv_files = sorted(input_dir.rglob("*.csv"))
    if len(csv_files) != 1:
        raise ValueError(
            f"Expected exactly one CSV under {input_dir}, found {len(csv_files)}."
        )
    return csv_files[0]


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)


def train_and_save(
    input_dir: Path,
    model_dir: Path,
    output_data_dir: Path,
) -> pd.DataFrame:
    data_path = find_training_csv(input_dir)
    dataset = load_clean_featured_data(data_path)
    features, target = split_features_target(dataset)

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        stratify=target,
        random_state=RANDOM_STATE,
    )

    rows: list[dict[str, float | str]] = []
    fitted_pipelines: dict[str, Pipeline] = {}
    for model_name, estimator in build_models().items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(x_train)),
                ("model", estimator),
            ]
        )
        pipeline.fit(x_train, y_train)
        metrics = evaluate_model(pipeline, x_test, y_test)
        rows.append({"model": model_name, **metrics})
        fitted_pipelines[model_name] = pipeline

    results = pd.DataFrame(rows).sort_values(by="f1", ascending=False)
    best_row = results.iloc[0]
    best_model_name = str(best_row["model"])
    best_pipeline = fitted_pipelines[best_model_name]

    model_dir.mkdir(parents=True, exist_ok=True)
    output_data_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, model_dir / "model.joblib")
    results.to_csv(model_dir / "training_results.csv", index=False)
    results.to_csv(output_data_dir / "training_results.csv", index=False)

    best_model = {
        "model": best_model_name,
        "selection_metric": "f1",
        "f1": float(best_row["f1"]),
        "random_state": RANDOM_STATE,
        "source_data": data_path.name,
    }
    training_metrics = {
        "best_model": best_model,
        "model_comparison": [
            {
                key: float(value) if isinstance(value, float) else value
                for key, value in row.items()
            }
            for row in results.to_dict(orient="records")
        ],
    }
    save_json(model_dir / "best_model.json", best_model)
    save_json(model_dir / "training_metrics.json", training_metrics)
    save_json(output_data_dir / "best_model.json", best_model)
    save_json(output_data_dir / "training_metrics.json", training_metrics)

    print("SageMaker training results")
    print("=" * 72)
    print(results.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"Selected model: {best_model_name}")
    print(f"Saved pipeline: {model_dir / 'model.joblib'}")
    print(f"Saved metrics: {output_data_dir / 'training_metrics.json'}")
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Churn360 models in SageMaker script mode."
    )
    parser.add_argument(
        "--input-dir",
        default=os.environ.get("SM_CHANNEL_TRAINING", "/opt/ml/input/data/training"),
    )
    parser.add_argument(
        "--model-dir",
        default=os.environ.get("SM_MODEL_DIR", "/opt/ml/model"),
    )
    parser.add_argument(
        "--output-data-dir",
        default=os.environ.get("SM_OUTPUT_DATA_DIR", "/opt/ml/output/data"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_and_save(
        input_dir=Path(args.input_dir),
        model_dir=Path(args.model_dir),
        output_data_dir=Path(args.output_data_dir),
    )


if __name__ == "__main__":
    main()
