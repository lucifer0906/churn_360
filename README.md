# Churn360

**Which 100 accounts should a retention team review first?**

Churn360 is a telecom retention analytics project built on the public IBM Telco Customer Churn sample. It connects a validated SQL warehouse, a customer review queue, a campaign calculator and a versioned prediction service.

[Watch the 49-second walkthrough](docs/walkthrough.mp4) · [Run locally](#run-locally) · [Business case](docs/business_case.md) · [Evaluation](docs/model_card.md) · [Operations](docs/operations.md)

![Retention dashboard showing 7,043 customers, 26.54% observed churn and a comparison of contract types](docs/screenshots/overview.png)

## What the data tells us

- **Where to investigate.** The 1,994 month-to-month customers in their first year account for 28.3% of customers and 54.8% of the 1,869 churn labels. A voluntary onboarding check-in is worth testing.
- **Whom to review.** In a separate research experiment, the top 100 scores included 84 historical churners. Random review would yield about 27 in expectation. Restricting random selection to early monthly accounts would yield about 52.
- **What remains unknown.** A historical churn label cannot establish who would respond to outreach. The [proposed pilot](docs/business_case.md) measures incremental retention. The calculator uses assumptions about campaign effectiveness and margin.

## Explore by role

| Area | Start here | What to look for |
| --- | --- | --- |
| Data analytics and BI | [Customer profile](notebooks/01_customer_profile.ipynb) · [SQL](sql) · [Segment explorer](docs/screenshots/analytics.png) | The difference between churn within a segment and a segment’s share of all churn |
| Product analytics | [Segment evidence](notebooks/02_segment_evidence.ipynb) · [Campaign scenarios](docs/screenshots/campaign.png) | Effect sizes, uncertainty, experiment design and break-even margin |
| Data science | [Model decisions](notebooks/03_model_decisions.ipynb) · [Reproducible study](src/train/study.py) | Cross-validation, calibration, ablation, cost thresholds, subgroups and SHAP |
| Data and analytics engineering | [Lineage](docs/lineage.md) · [dbt](warehouse) · [Airflow](dags/churn360_training_dag.py) | Snapshot identity, SQL transformations, rejected inputs and safe replay |
| ML engineering and MLOps | [API](src/api) · [Promotion](src/train/release.py) · [Benchmarks](docs/performance_report.md) | What can fail between training, model promotion and a request |

## Run locally

Use Python 3.12. Run from this directory. The first installation and dataset download require internet access. The basic demo needs no AWS account, Docker daemon or DVC credentials.

On macOS or Linux, create and activate an environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell, use the Python launcher.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Then run these commands on either platform.

```bash
python -m pip install -c constraints.txt -r requirements.txt
python scripts/bootstrap.py
python scripts/run_demo.py
```

Open [the dashboard](http://127.0.0.1:8501) or [Swagger](http://127.0.0.1:8000/docs). Stop both services with Ctrl+C. For occupied ports use `python scripts/run_demo.py --api-port 8106 --ui-port 8502`. The [operations guide](docs/operations.md) covers local data, a forced rebuild, missing artifacts and optional services.

### One-minute tour

1. **Overview** — Filter by service and tenure. Compare the two different denominators in the contract charts.
2. **Analytics** — Filter by contract, export a segment summary and inspect customer records or the full-sample association tests.
3. **Retention** — Score the 100 examples, adjust the review capacity, inspect a [ranked account](docs/screenshots/queue.png) and request a [local explanation](docs/screenshots/explanation.png). Try the calculator with a different contact cost.
4. **Model lab** — Change the [review budget](docs/screenshots/model.png) and inspect calibration, subgroup errors and global contributions.
5. **Engineering** — Check the [served version](docs/screenshots/engineering.png) and simulate a charge shift without sending customer data.

## Design

```mermaid
flowchart TD
    IBM[IBM historical CSV] --> Check{Schema and key checks}
    Check -->|Invalid| Reject[Reasons and source row numbers]
    Check -->|Valid| Snap[Content-addressed snapshot]
    Snap --> Files[CSV and Parquet]
    Snap --> DB[DuckDB and dbt views]
    DB --> BI[Segment analytics]
    Snap --> Fit[Train three pipelines]
    Fit --> Registry[MLflow runs and F1 gate]
    Registry --> Bundle[Versioned model, SHAP reference and drift baseline]
    Bundle --> API[FastAPI]
    API --> UI[Streamlit]
    BI --> UI
    Snap --> Study[Separate cross-validation study]
    Study --> UI
    API --> Prom[Prometheus and Grafana]
    DAG[Optional Airflow DAG] -.-> Check
    DAG -.-> Fit
```

### Two different evaluations

| Workflow | How it was evaluated | Result |
| --- | --- | --- |
| Serving demo | 80/20 stratified split, seed 42. Highest validation F1 among three models | Balanced logistic regression, F1 **0.6155**, ROC-AUC **0.8469** |
| Research challenger | Five-fold selection inside a development set, seed 731. Reserved 1,409-row test partition | Unweighted logistic regression, ROC-AUC **0.8547**, average precision **0.6744**, Brier **0.1315** |

The API uses the first workflow. The second workflow is a separate experiment on the same historical dataset. Its results are not external validation. The dashboard’s example batch can overlap the training data and is only a product demonstration. At the research cutoff, false-positive rates differed materially between senior and other non-churners. See [responsible use](docs/responsible_ai_statement.md) before interpreting a score.

## Reproduce the work

```bash
python -m pip install -c constraints.txt -r requirements-dev.txt
python -m pytest -q
ruff check
ruff format --check
python -m scripts.smoke
python -m src.analytics.report
python -m src.train.study
python -m scripts.benchmark
```

The smoke check requires bootstrap. Report commands refresh the corresponding CSV or JSON files in [reports](reports). The benchmark uses a temporary local API on port 8197. Install `requirements-notebooks.txt` with the same constraints to run the notebooks in a Python 3.12 Jupyter kernel. Use a separate environment for dbt as described in [lineage](docs/lineage.md).

[IBM source](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv) · [Data card](docs/data_card.md) · [Original academic brief](Churn360_Project_Spec.md) · [Interview guide](docs/portfolio.md)

This educational project supports human review. Use the included public examples. It has no production authentication, contact-consent system or automated campaign execution.
