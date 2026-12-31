from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mlflow

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DEFAULT_MODEL_NAME, DEFAULT_TRACKING_URI

DEFAULT_BEST_MODEL_PATH = PROJECT_ROOT / "reports" / "best_model.json"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Register the selected MLflow run as the champion model."
    )
    parser.add_argument("--best-model-path", default=str(DEFAULT_BEST_MODEL_PATH))
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--tracking-uri", default=DEFAULT_TRACKING_URI)
    parser.add_argument("--rollback", action="store_true")
    args = parser.parse_args()

    from src.train.release import promote, rollback

    mlflow.set_tracking_uri(args.tracking_uri)
    if args.rollback:
        print(rollback())
    else:
        print(promote(json.loads(Path(args.best_model_path).read_text()), args.model_name))


if __name__ == "__main__":
    main()
