from __future__ import annotations

from collections import defaultdict, deque
import json
from threading import Lock

import numpy as np

from prometheus_client import Counter, Gauge, Histogram


DRIFT_FEATURES = ("MonthlyCharges", "tenure")
DRIFT_WINDOW_SIZE = 200
THRESHOLD = 0.15

PREDICTIONS_TOTAL = Counter(
    "churn360_predictions_total",
    "Total successful churn predictions returned by the API.",
    ["churn_label"],
)
FEATURE_DRIFT_PSI = Gauge(
    "churn360_feature_drift_psi",
    "Population stability index for recent prediction inputs compared with training data.",
    ["feature"],
)
FEATURE_DRIFT_DETECTED = Gauge(
    "churn360_feature_drift_detected",
    "One when feature PSI exceeds the configured drift threshold.",
    ["feature"],
)
INPUT_MONTHLY_CHARGES = Histogram(
    "churn360_input_monthly_charges",
    "MonthlyCharges values received by the prediction API.",
    buckets=(20, 40, 60, 80, 100, 120, 160, 200, 250, float("inf")),
)
INPUT_TENURE = Histogram(
    "churn360_input_tenure",
    "Tenure values received by the prediction API.",
    buckets=(0, 6, 12, 24, 36, 48, 60, 72, float("inf")),
)


WINDOW = Gauge("churn360_drift_sample_count", "Inputs in the current model window")
AVAILABLE = Gauge("churn360_drift_ready", "One when a real baseline and full window exist")


def psi(reference, observed):
    """Jeffreys smoothing keeps sparse-bin divergences finite."""

    def normalize(counts):
        smoothed = np.asarray(counts, dtype=float) + 0.5
        return smoothed / smoothed.sum(axis=-1, keepdims=True)

    expected = normalize(reference)
    actual = normalize(observed)
    return np.sum((actual - expected) * np.log(actual / expected), axis=-1)


class DriftMonitor:
    def __init__(self):
        self.lock = Lock()
        self.values = defaultdict(lambda: deque(maxlen=DRIFT_WINDOW_SIZE))
        self.rid = None
        self.baseline = None

    def record(self, release, rows):
        with self.lock:
            if self.rid != release.info["run_id"]:
                self.rid = release.info["run_id"]
                self.values.clear()
                self.baseline = None
                AVAILABLE.set(0)
                WINDOW.set(0)
                for feature in DRIFT_FEATURES:
                    FEATURE_DRIFT_PSI.labels(feature).set(float("nan"))
                    FEATURE_DRIFT_DETECTED.labels(feature).set(float("nan"))
                self.baseline = json.loads((release.path / "baseline.json").read_text())
            if not self.baseline:
                return
            for feature in DRIFT_FEATURES:
                recent = self.values[feature]
                recent.extend(getattr(r, feature) for r in rows[-DRIFT_WINDOW_SIZE:])
                WINDOW.set(len(recent))
                if len(recent) == DRIFT_WINDOW_SIZE:
                    ref = self.baseline[feature]
                    actual = np.histogram(recent, [-np.inf, *ref["edges"], np.inf])[0]
                    value = float(psi(ref["counts"], actual))
                    FEATURE_DRIFT_PSI.labels(feature).set(value)
                    FEATURE_DRIFT_DETECTED.labels(feature).set(float(value >= THRESHOLD))
            AVAILABLE.set(float(len(self.values["tenure"]) == DRIFT_WINDOW_SIZE))


monitor = DriftMonitor()


def observe(release, rows, labels):
    for row, label in zip(rows, labels, strict=True):
        PREDICTIONS_TOTAL.labels(churn_label=label).inc()
        INPUT_MONTHLY_CHARGES.observe(row.MonthlyCharges)
        INPUT_TENURE.observe(row.tenure)
    try:
        monitor.record(release, rows)
    except (ValueError, KeyError, OSError, TypeError):
        AVAILABLE.set(0)
