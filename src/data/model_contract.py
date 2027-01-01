"""Smoke-test the same inference contract during promotion and serving."""

import pandas as pd

from src.data.load_and_clean import add_inference_features
from src.data.schema import EXAMPLE


def verify_model(model):
    score = float(model.predict_proba(add_inference_features(pd.DataFrame([EXAMPLE])))[0, 1])
    if not 0 <= score <= 1:
        raise ValueError("Invalid model score")
