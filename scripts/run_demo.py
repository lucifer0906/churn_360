"""Run both local services and stop them together."""

import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import urlopen
from urllib.error import URLError

ROOT = Path(__file__).resolve().parents[1]


def main():
    port = os.getenv("CHURN360_PORT", "8000")
    url = f"http://127.0.0.1:{port}"
    procs = []
    try:
        procs.append(
            subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "src.api.main:app", "--port", port], cwd=ROOT
            )
        )
        for _ in range(120):
            if procs[0].poll() is not None:
                raise SystemExit("API exited. Check port availability.")
            try:
                with urlopen(url + "/ready", timeout=3):
                    break
            except (URLError, TimeoutError):
                time.sleep(0.5)
        else:
            raise SystemExit("API not ready. Run python scripts/bootstrap.py first.")
        procs.append(
            subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "streamlit",
                    "run",
                    "frontend/app.py",
                    "--server.headless=true",
                    "--server.address=127.0.0.1",
                    "--server.port=8501",
                ],
                cwd=ROOT,
                env={**os.environ, "CHURN360_API_URL": url},
            )
        )
        print("Console http://127.0.0.1:8501 · API", url + "/docs", flush=True)
        while all(p.poll() is None for p in procs):
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
                p.wait(timeout=15)


if __name__ == "__main__":
    main()
