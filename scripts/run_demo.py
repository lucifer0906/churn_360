"""Run both local services and stop them together."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import urlopen
from urllib.error import URLError

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ui-port", type=int, default=8501)
    parser.add_argument("--ui-host", default="127.0.0.1")
    parser.add_argument("--api-port", type=int)
    args = parser.parse_args()
    port = str(args.api_port) if args.api_port else os.getenv("CHURN360_PORT", "8000")
    url = f"http://127.0.0.1:{port}"
    preview_host = os.getenv("CODEX_PREVIEW_HOST")
    browser_args = [f"--browser.serverAddress={preview_host}"] if preview_host else []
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
                    *browser_args,
                    f"--server.address={args.ui_host}",
                    f"--server.port={args.ui_port}",
                ],
                cwd=ROOT,
                env={**os.environ, "CHURN360_API_URL": url},
            )
        )
        print(f"Console http://127.0.0.1:{args.ui_port} · API", url + "/docs", flush=True)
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
