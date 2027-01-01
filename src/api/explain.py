from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


class ExplanationError(RuntimeError):
    """Raised when an explanation cannot be calculated safely."""


@dataclass(frozen=True)
class FeatureContribution:
    feature: str
    value: str | int | float
    shap_value: float
    impact: str

    def as_dict(self) -> dict[str, str | int | float]:
        return {
            "feature": self.feature,
            "value": self.value,
            "shap_value": self.shap_value,
            "impact": self.impact,
        }


def _as_dense(values: Any) -> np.ndarray:
    if hasattr(values, "toarray"):
        values = values.toarray()
    return np.asarray(values, dtype=float)


def _safe_value(value: Any) -> str | int | float:
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        if not np.isfinite(number):
            raise ExplanationError("The customer feature values contain a non-finite number.")
        return number
    return str(value)


def _source_feature_names(preprocessor: Any) -> list[str]:
    """Map every transformed column back to its source engineered feature."""
    names: list[str] = []
    for transformer_name, transformer, columns in preprocessor.transformers_:
        if transformer == "drop":
            continue
        column_names = list(columns)
        if transformer_name == "numeric":
            names.extend(column_names)
            continue

        if transformer_name == "categorical":
            encoder = transformer.named_steps["onehot"]
            for column, categories in zip(column_names, encoder.categories_):
                names.extend([column] * len(categories))
            continue

        raise ExplanationError(
            f"Unsupported preprocessor component '{transformer_name}' for SHAP explanations."
        )
    return names


@dataclass
class ProbabilityShapExplainer:
    """A cached model-agnostic SHAP explainer for a fitted sklearn pipeline.

    The classifier is explained after the pipeline's own fitted preprocessor. Its
    prediction function returns churn probabilities directly, so returned SHAP
    values are on the probability scale rather than log-odds.
    """

    pipeline: Any
    explainer: Any
    source_feature_names: list[str]

    def explain(
        self,
        feature_frame: pd.DataFrame,
    ) -> tuple[float, list[FeatureContribution]]:
        transformed = _as_dense(self.pipeline.named_steps["preprocessor"].transform(feature_frame))
        expected_columns = len(self.source_feature_names)
        if transformed.shape != (1, expected_columns):
            raise ExplanationError("The transformed customer input has an unexpected shape.")

        explanation = self.explainer(
            transformed,
            max_evals=2 * expected_columns + 1,
        )
        values = np.asarray(explanation.values, dtype=float)
        base_values = np.asarray(explanation.base_values, dtype=float)
        if values.shape != (1, expected_columns) or base_values.size != 1:
            raise ExplanationError("SHAP returned an unexpected explanation shape.")
        if not np.isfinite(values).all() or not np.isfinite(base_values).all():
            raise ExplanationError("SHAP returned non-finite contribution values.")

        grouped: dict[str, float] = {}
        for feature_name, shap_value in zip(self.source_feature_names, values[0]):
            grouped[feature_name] = grouped.get(feature_name, 0.0) + float(shap_value)

        contributions: list[FeatureContribution] = []
        for feature_name, shap_value in grouped.items():
            if shap_value > 1e-12:
                impact = "increases_churn"
            elif shap_value < -1e-12:
                impact = "decreases_churn"
            else:
                impact = "neutral"
            contributions.append(
                FeatureContribution(
                    feature=feature_name,
                    value="Training median"
                    if pd.isna(feature_frame.iloc[0][feature_name])
                    else _safe_value(feature_frame.iloc[0][feature_name]),
                    shap_value=shap_value,
                    impact=impact,
                )
            )

        contributions.sort(key=lambda item: abs(item.shap_value), reverse=True)
        return float(base_values.reshape(-1)[0]), contributions


def create_probability_explainer(
    pipeline: Any,
    background_features: pd.DataFrame,
) -> ProbabilityShapExplainer:
    """Create a probability-scale SHAP explainer using real training features."""
    try:
        import shap
    except ImportError as exc:
        raise ExplanationError("SHAP is not installed in the API environment.") from exc

    if not hasattr(pipeline, "named_steps") or {
        "preprocessor",
        "model",
    } - set(pipeline.named_steps):
        raise ExplanationError("The champion model is not a supported preprocessing pipeline.")
    if background_features.empty:
        raise ExplanationError("The SHAP background dataset is empty.")

    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["model"]
    if not hasattr(classifier, "predict_proba"):
        raise ExplanationError("The champion classifier does not provide probabilities.")

    transformed_background = _as_dense(preprocessor.transform(background_features))
    source_feature_names = _source_feature_names(preprocessor)
    if transformed_background.shape[1] != len(source_feature_names):
        raise ExplanationError("Could not map transformed features to their source features.")
    if not np.isfinite(transformed_background).all():
        raise ExplanationError("The SHAP background dataset contains non-finite values.")

    def predict_churn_probability(values: np.ndarray) -> np.ndarray:
        return classifier.predict_proba(values)[:, 1]

    explainer = shap.Explainer(
        predict_churn_probability,
        transformed_background,
        algorithm="permutation",
        seed=42,
    )
    return ProbabilityShapExplainer(pipeline, explainer, source_feature_names)
