import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STATE = (PROJECT_ROOT / os.getenv("CHURN360_HOME", ".runtime")).resolve()
DEFAULT_EXPERIMENT_NAME = "churn360-baselines"
DEFAULT_MODEL_NAME = "churn360-champion"
DEFAULT_TRACKING_URI = os.getenv(
    "CHURN360_TRACKING_URI", f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
)
