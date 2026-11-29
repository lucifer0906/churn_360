# Churn360

Churn360 is an end-to-end MLOps course project for telecom customer churn prediction and retention decision support. It combines reproducible data and model workflows with model serving, orchestration, monitoring, explainability, and a local Streamlit presentation console.

> Decision support, not an automatic decision.

## Industry Problem

Customer attrition reduces recurring revenue and makes acquisition costs harder to recover. Retention teams need a practical way to identify customers worth reviewing while retaining human judgement over whether, when, and how to contact them.

## Objectives

- Train and compare Logistic Regression, Random Forest, and XGBoost churn models.
- Select and register a champion model by validation F1 score.
- Serve predictions and local SHAP explanations through FastAPI.
- Version datasets and MLflow artifacts with DVC.
- Orchestrate repeatable training with Airflow.
- Observe service health, latency, errors, predictions, and input drift with Prometheus and Grafana.
- Present predictions, batch scoring, monitoring, and explanations in the Streamlit Retention Console.

## Architecture

```mermaid
flowchart LR
    Data[IBM Telco Customer Churn data] --> DVC[DVC data versioning]
    DVC --> Prep[Cleaning and feature engineering]
    Prep --> Airflow[Airflow orchestration]
    Airflow --> Train[Train three candidate models]
    Train --> MLflow[MLflow experiments]
    MLflow --> Registry[MLflow Model Registry champion alias]
    Registry --> API[FastAPI prediction API]
    API --> Console[Streamlit Retention Console]
    API -. local explanations .-> SHAP[SHAP]
    API -. metrics .-> Prometheus[Prometheus]
    Prometheus --> Grafana[Grafana]
    DVC -. remote storage .-> S3[AWS S3]
    S3 -. optional training input .-> SageMaker[AWS SageMaker training code]
```

## Technology Stack

| Area | Tools |
| --- | --- |
| Data and models | Pandas, NumPy, scikit-learn, XGBoost |
| Experiment tracking and registry | MLflow |
| API | FastAPI, Uvicorn |
| Explainability | SHAP |
| Frontend | Streamlit, Altair, Requests |
| Data versioning | DVC with S3 remote support |
| Orchestration | Apache Airflow |
| Monitoring | Prometheus, Grafana |
| Delivery | Docker Compose, GitHub Actions |

## Dataset

The project uses the IBM Telco Customer Churn dataset. The verified local source has 7,043 rows and 21 columns. `Churn` is the binary target, and `customerID` is removed before training. Blank `TotalCharges` values are converted to numeric and median-imputed. Two features are engineered: `MonthlyChargesPerTenure` and `TenureGroup`.

See [the data card](docs/data_card.md) for processing details, limitations, and privacy considerations.

## ML Pipeline

The pipeline uses a stratified 80/20 split with random seed 42. Numeric inputs use median imputation and standard scaling; categorical inputs use most-frequent imputation and one-hot encoding. Each candidate estimator is combined with the same `ColumnTransformer` in a scikit-learn `Pipeline`.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.7395 | 0.5061 | 0.7807 | 0.6141 | 0.8469 |
| XGBoost | 0.8034 | 0.6622 | 0.5294 | 0.5884 | 0.8397 |
| Random Forest | 0.7850 | 0.6291 | 0.4626 | 0.5331 | 0.8249 |

The saved champion report is Logistic Regression because it has the highest F1 score. Full context is in the [model card](docs/model_card.md) and [performance report](docs/performance_report.md).

## MLflow

Training records parameters, metrics, model artifacts, and input examples in MLflow. The selected model is registered as `churn360-champion` and served by the `champion` alias:

```text
models:/churn360-champion@champion
```

Run local training and open MLflow:

```powershell
python src/train/train.py
mlflow ui --backend-store-uri "sqlite:///mlflow.db"
```

MLflow UI: http://127.0.0.1:5000

## Airflow Orchestration

The `churn360_training_pipeline` DAG runs ingestion, validation, preprocessing, feature engineering, training, evaluation, and model registration.

```powershell
docker compose --profile airflow up --build airflow-init airflow-webserver airflow-scheduler
```

Airflow UI: http://127.0.0.1:8080. Login: `admin / admin`.

## FastAPI And Docker

The API provides:

```text
GET  /health
POST /predict
POST /predict/batch
POST /explain
GET  /metrics
```

Start the API container:

```powershell
docker compose up --build
```

Swagger UI: http://127.0.0.1:8000/docs

The API Docker image uses `requirements-api.txt`. The Streamlit frontend is intentionally not containerized.

## Monitoring

Prometheus instruments API health, request traffic, latency, errors, churn outcomes, and PSI-based input drift for `MonthlyCharges` and `tenure`. The drift monitor uses a rolling 20-input window and flags PSI values at or above 0.2.

```powershell
docker compose --profile monitoring up --build
```

Prometheus: http://127.0.0.1:9090

Grafana: http://127.0.0.1:3000 (`admin / admin`)

## GitHub Actions

Every push and pull request to `main` runs unit/API tests, the saved-model F1 quality gate, and an API Docker build through `.github/workflows/ci.yml`.

## DVC And AWS S3

DVC tracks the source and processed data plus local MLflow artifacts through pointer files. Restore artifacts after cloning with:

```powershell
dvc pull
```

The shared DVC configuration references the project S3 remote. Local absolute paths and AWS profile selection are kept in ignored `.dvc/config.local`; credentials are never committed.

## SageMaker Status

The optional SageMaker training implementation is complete and tested locally. It uses the same three candidates, selects F1, writes the winning pipeline and metrics, and does not create an endpoint.

Completed cloud setup:

- AWS Free Plan account, S3 bucket, IAM user, and SageMaker execution role configured.
- AWS CLI configured and DVC objects uploaded to S3.
- Processed CSV uploaded to the SageMaker input prefix.
- SageMaker training code implemented and locally tested.

Pending cloud work:

- Submit and complete a SageMaker training job.
- Capture CloudWatch training-job logs.
- Complete final cloud teardown.

The blocker is an AWS quota of zero `ml.m5.large` training instances. A quota increase request is awaiting AWS approval. No successful SageMaker job or CloudWatch training evidence is claimed.

The submission script is safe by default:

```powershell
python scripts/submit_sagemaker_training.py
```

It requires `--confirm-submit` before it can create a training job.

## SHAP Explainability

`POST /explain` produces a local, probability-scale SHAP explanation only when it is requested. It uses a fixed-seed sample of up to 50 real training rows as background data, applies the champion pipeline's fitted preprocessor, and explains the classifier's churn-probability output with SHAP permutation explanations. Returned contributions are grouped back to their source features.

The response includes a base probability, all feature contributions, top increasing and decreasing contributors, and a reconstructed probability. Base value plus all contributions is checked against the churn probability within `1e-6`.

## Streamlit Retention Console

The local **Churn360 - Retention Console** provides:

- Single-customer churn scoring with loyal and risky demo presets.
- On-demand SHAP explanation charts for an individual prediction.
- CSV batch scoring through `/predict/batch`, with validation and download.
- API and model report status, service links, and the existing drift simulator.

It communicates with FastAPI over HTTP using `CHURN360_API_URL`. It does not load or train a model itself.

## Installation And Presentation Runbook

Create and activate the virtual environment:

```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

Install training and API dependencies when working outside Docker:

```powershell
python -m pip install -r requirements.txt
```

For the live presentation, use two terminals.

**Terminal 1: FastAPI backend**

```powershell
docker compose up --build
```

**Terminal 2: Streamlit frontend**

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-frontend.txt
$env:CHURN360_API_URL = "http://127.0.0.1:8000"
streamlit run frontend/app.py
```

Open the console at http://localhost:8501.

## Testing

```powershell
python -m pytest -q
python -m py_compile src\api\main.py src\api\explain.py frontend\app.py
docker compose config
```

The test suite covers data processing, single prediction, batch prediction, SHAP explanations, validation errors, missing SHAP background data, safe non-finite SHAP handling, and frontend CSV utilities.

## Responsible AI

Churn360 supports human review rather than automatic customer decisions. Its SHAP explanations describe model behavior and are not causal evidence. The project makes no fairness or bias claim without a dedicated evaluation. See the [Responsible AI statement](docs/responsible_ai_statement.md).

## Current Limitations

- Evaluation is based on a public historical dataset and one saved holdout split.
- Production latency, throughput, error-rate, and fairness measurements are pending.
- Drift monitoring is an operational signal and does not automatically retrain the model.
- SHAP requires DVC-restored background data and is intended for one customer at a time.
- SageMaker cloud execution remains pending AWS quota approval.
