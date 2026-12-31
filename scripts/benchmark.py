"""Loopback-only microbenchmark with synthetic demo traffic and seeded drift tests."""

import json
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import numpy as np
import requests
from src.config import PROJECT_ROOT, STATE
from src.data.schema import EXAMPLE
from src.monitoring.drift import THRESHOLD, DRIFT_WINDOW_SIZE, psi


def simulate(reference, seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    for feature, ref in reference.items():
        counts = np.asarray(ref["counts"])
        baseline = counts / counts.sum()
        for size in [20, DRIFT_WINDOW_SIZE, 500]:
            for shift in [0, 0.15, 0.30]:
                shifted = (1 - shift) * baseline
                shifted[-1] += shift
                samples = rng.multinomial(size, shifted, size=10000)
                values = psi(counts, samples)
                rows.append(
                    dict(
                        feature=feature,
                        window=size,
                        shift=shift,
                        alert_share=float(np.mean(values >= THRESHOLD)),
                        p99=float(np.quantile(values, 0.99)),
                    )
                )
    return rows


def measure(url, path, rows, n, workers):
    body = EXAMPLE if rows == 1 else [EXAMPLE] * rows

    def once(_):
        start = time.perf_counter()
        response = requests.post(url + path, json=body, headers={"X-Demo": "true"}, timeout=120)
        return (time.perf_counter() - start) * 1000, response.status_code

    cold, status = once(0)
    if status != 200:
        raise RuntimeError((path, status))
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        runs = list(pool.map(once, range(n)))
    duration = time.perf_counter() - start
    elapsed, codes = zip(*runs)
    return dict(
        endpoint=path,
        rows_per_request=rows,
        workers=workers,
        requests=n,
        errors=sum(code != 200 for code in codes),
        first_ms=round(cold, 2),
        **{f"p{k}_ms": round(float(np.percentile(elapsed, k)), 2) for k in [50, 95, 99]},
        rows_per_s=round(rows * n / duration, 2),
    )


def main():
    url = "http://127.0.0.1:8197"
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "src.api.main:app", "--port", "8197", "--no-access-log"]
    )
    try:
        for _ in range(120):
            if server.poll() is not None:
                raise RuntimeError("API stopped")
            try:
                if requests.get(url + "/health", timeout=1).ok:
                    break
            except requests.RequestException:
                time.sleep(0.5)
        cases = [
            ("/predict", 1, 100, 1),
            ("/predict", 1, 100, 4),
            ("/predict/batch", 100, 50, 1),
            ("/explain", 1, 30, 1),
        ]
        performance = [measure(url, *case) for case in cases]
        info = requests.get(url + "/model/info", timeout=5).json()
        baseline = json.loads((STATE / info["run_id"] / "baseline.json").read_text())
        cgroup = Path("/sys/fs/cgroup/cpu.max")
        output = dict(
            python=platform.python_version(),
            platform=platform.system(),
            cpu_quota=cgroup.read_text().strip() if cgroup.exists() else None,
            run=info["run_id"],
            performance=performance,
            psi_threshold=THRESHOLD,
            simulations=simulate(baseline),
        )
        (PROJECT_ROOT / "reports" / "benchmark.json").write_text(json.dumps(output, indent=2))
        print(performance)
    finally:
        server.terminate()
        server.wait(30)


if __name__ == "__main__":
    main()
