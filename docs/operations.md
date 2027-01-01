# Run and maintain Churn360

Use the [quick start](../README.md#run-locally) from the repository root. The Python 3.12 demo uses one local writer and one API worker. Stop local writers before running dbt, switching datasets or starting another training run.

## Prepare or restore the demo

1. `python scripts/bootstrap.py` uses `data/raw/Telco-Customer-Churn.csv` or `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`, in that order. If neither exists it downloads the [IBM sample](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv). To work offline after package installation, place an unchanged copy there first.
2. Bootstrap checks SHA-256 after normalizing line endings to CRLF, validates the file, then writes the [warehouse](lineage.md). A checksum mismatch stops the run and preserves the local file. For experiments with other data use a separate `CHURN360_HOME` and the warehouse CLI. The published study and examples refer to IBM data.
3. Training fits three pipelines and records them in MLflow. The highest validation F1 must reach 0.60, match the recorded run, model, data fingerprint and metrics, and avoid regression against an incumbent evaluated on the same dataset and seed. These rules are for the demo. Promotion also checks an example prediction.
4. Rerunning bootstrap reuses a matching release if it loads and the reference files exist. Use `python scripts/bootstrap.py --rebuild` after changing training code or to create a new release. An identical warehouse input reports `inserted: 0`.
5. With development dependencies installed, run `python -m scripts.smoke`. It checks live model identity, consistency for a missing total bill across single and batch predictions, and explanation reconstruction through FastAPI. Then run `python scripts/run_demo.py`.

### State and rollback

| Location | Purpose |
|---|---|
| `.runtime/customers.duckdb` and `.runtime/snapshots/` | Analytics, validation evidence and replayable input |
| `.runtime/training_results.csv` and `.runtime/best_model.json` | Most recent completed bootstrap training comparison |
| `mlflow.db` and `mlruns/` | Default registry database and local artifacts. Keep them together. |
| `.runtime/<run_id>/` | Model, metadata, training-only SHAP reference and PSI baseline |
| `.runtime/active.json` | Current release and previous run ID |

Set `CHURN360_HOME` before starting all processes to change the state directory. Set `CHURN360_TRACKING_URI` separately to change the MLflow database. Use a separate database and state directory for independent projects. Only load trusted artifacts. Joblib deserialization can execute code. Keep the state directory private and read-only to the serving container.

To reverse a promotion, use `python src/train/register_model.py --rollback`, verify `GET /model/info`, then run the smoke check. This requires a previous release and the same registry. Promotion and rollback update the MLflow champion alias and atomically replace the local pointer. The API reads the pointer for each request. Changing an alias manually has no effect on serving. A request in progress keeps its original model. Rescore a queue after a switch. The last training report may describe a different run.

If the pointer or model is damaged, preserve the old state, choose a fresh state directory and rebuild from the verified data. Do not replace individual reference files across versions. The historical DVC pointers require access to the original S3 remote. They are optional and may describe older preprocessing. Use a separate checkout if restoring them.

## HTTP contract

Use [Swagger](http://127.0.0.1:8000/docs) or run this example with the API up.

```python
import requests
from src.data.schema import EXAMPLE

response = requests.post(
    "http://127.0.0.1:8000/predict",
    json={**EXAMPLE, "TotalCharges": None},
    headers={"X-Demo": "true"},
    timeout=30,
)
response.raise_for_status()
print(response.json())
```

| Endpoint | Expected behavior |
|---|---|
| GET /health | Process liveness, independent of the release |
| GET /ready | Loads and scores a reference row on first use of a release. Returns 503 if unavailable. |
| GET /model/info | Model version, run, training data fingerprint, source commit when available, and selection metrics |
| POST /predict | One [customer object](../src/data/schema.py) with all 19 fields |
| POST /predict/batch | JSON array of 1 to 10,000 customer objects. Responses preserve input order. |
| POST /explain | Single prediction with signed contributions. Allow extra time for the initial call. |
| GET /metrics | Prometheus exposition for local diagnostics |

**Migration from the original API.** Empty and partial payloads, unknown fields, invalid amounts and contradictory service selections return 422. Send JSON `null` for a missing `TotalCharges`. Omit identifiers and outcomes. Earlier clients that relied on implicit customer defaults must send the full object. Treat validation messages and exports as sensitive.

## Troubleshooting

- **Port in use.** Try `python scripts/run_demo.py --api-port 8106 --ui-port 8502`. The launcher passes the API address to Streamlit.
- **Scoring unavailable.** Check readiness, the state directory and permissions. A healthy process may have no model. A missing SHAP reference separately disables explanations.
- **No drift reading.** Check `churn360_drift_ready` and `churn360_drift_sample_count`. The 200-row window is local to the API process and resets when it begins observing a different run. The dashboard sets `X-Demo: true` to exclude examples from input monitoring. HTTP instrumentation still counts requests. The dashboard simulation is isolated. On a disposable instance only, `python scripts/simulate_drift.py` sends 200 shifted inputs to the actual counters. See [measurements](performance_report.md).
- **Warehouse locked.** Stop conflicting processes before retrying. Inspect the quality report under the snapshot digest for rejected rows.

## Optional infrastructure

- **Docker API.** Bootstrap on the host, stop any competing API on port 8000 and run `docker compose up --build api`. Compose mounts the state read-only. The service UID defaults to 1000. On Linux with another non-root UID, export `CHURN360_API_UID=$(id -u)` first. Use `docker compose down` to stop it.
- **Monitoring.** `docker compose --profile monitoring up --build` starts Prometheus on 9090 and Grafana on 3000 alongside the API. Set `GRAFANA_PASSWORD` before use. Reserve port 3000 for one service.
- **Airflow.** Use `docker compose --profile airflow up --build airflow-webserver airflow-scheduler` in a disposable checkout with the IBM file and writable project mount. Initialization creates a local demo admin account with default credentials. Keep it on loopback. The monthly DAG reprocesses the available snapshot. It cannot create new observations. Avoid sharing local MLflow artifact paths across host and container installations.
- **SageMaker.** `python scripts/submit_sagemaker_training.py` prints a dry run. Submission requires explicit confirmation, AWS credentials, `CHURN360_ROLE_ARN` and `CHURN360_BUCKET` or explicit S3 paths. The image is region-specific to ap-south-1. Verify the image, quota, permissions and cost before considering a job.

These services have no production access policy. Keep them private and use public examples only. The optional Airflow and monitoring profiles received Compose configuration checks. End-to-end orchestration, Grafana operation and AWS execution remain unverified.
