import json
from types import SimpleNamespace
from src.monitoring.drift import DriftMonitor, AVAILABLE, FEATURE_DRIFT_DETECTED, psi


def test_window_and_release_reset(tmp_path):
    ref = {"edges": [30], "counts": [500, 500]}
    (tmp_path / "baseline.json").write_text(json.dumps({"tenure": ref, "MonthlyCharges": ref}))
    release = SimpleNamespace(info={"run_id": "first"}, path=tmp_path)
    row = SimpleNamespace(tenure=50, MonthlyCharges=80)
    monitor = DriftMonitor()
    monitor.record(release, [row] * 199)
    assert AVAILABLE._value.get() == 0
    monitor.record(release, [row])
    assert AVAILABLE._value.get() == 1
    assert FEATURE_DRIFT_DETECTED.labels("tenure")._value.get() == 1
    release.info["run_id"] = "second"
    monitor.record(release, [row])
    assert AVAILABLE._value.get() == 0
    assert psi([100, 100], [100, 100]) == 0
