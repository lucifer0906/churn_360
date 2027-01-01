# Presenting Churn360 in an interview

Start with one question. **If a team could review only 100 accounts, how would you decide which ones deserve attention?** Use the same evidence for each application and tailor the depth to the role. Choose a résumé line only if you can reproduce the result and explain your contribution.

## Data analyst or BI intern

**Résumé example** — Analyzed 7,043 telecom accounts in SQL and built a filterable dashboard showing that first-year monthly subscribers comprised 28.3% of accounts and 54.8% of observed churn.

Show the [segment query](../sql/priorities.sql), the [profile notebook](../notebooks/01_customer_profile.ipynb) and the two charts on Overview. Explain why dividing 1,024 by 1,994 gives the segment’s churn rate of 51.4%, while dividing by 1,869 gives its share of total churn. Ask whether pricing, acquisition channel or customer mix could explain some of the association.

## Product analytics intern

**Résumé example** — Designed a 90-day randomized retention pilot and built a campaign calculator that estimates break-even uplift under budget, capacity and margin constraints.

Open the [pilot brief](business_case.md) and change the contact cost in Retention. With $5 per contact and $120 contribution margin per additional retained account, break-even is 4.17 percentage points of incremental retention. At an assumed six-point effect and 100 contacts, net value would be $220. Show how the decision changes at three points. Only a controlled test could establish the incremental effect.

## Data science intern

**Résumé example** — Compared logistic models using fivefold development predictions and evaluated ranking, calibration and subgroup errors on 1,409 reserved observations. The top 100 scores included 84 historical churners, 3.16 times random expectation.

Walk through the [decision notebook](../notebooks/03_model_decisions.ipynb). The top 100 captured 84 of 374 positives, or 22.5% recall. Expanding to 200 captured 143 at lower precision. Explain why the research model is separate from the service. The model that ranks well can still misestimate probabilities. Discuss the [subgroup findings](responsible_ai_statement.md) before recommending outreach.

## Data engineering or analytics engineering intern

**Résumé example** — Built a repeatable CSV-to-Parquet and DuckDB pipeline with schema validation, rejected-row reports, snapshot-level reconciliation and two tested dbt views.

Run `python -m src.data.warehouse` twice after bootstrap. Show the digest and zero added rows on replay. Open the [warehouse tests](../tests/test_warehouse.py) and [lineage guide](lineage.md). Explain how the customer key is scoped to a snapshot and why a changed source file must be identified separately. A changed row order creates a new file digest. DuckDB is convenient for one local writer. Concurrent ingestion would require a different coordination strategy.

## ML engineering or MLOps intern

**Résumé example** — Integrated MLflow model promotion and rollback with versioned FastAPI scoring, on-demand SHAP explanations and release-specific drift monitoring. Measured 36.8 ms p95 for serial predictions on a local two-CPU benchmark.

Show [rejected candidates](../tests/test_release.py), `/ready`, `/model/info` and [rollback](operations.md#state-and-rollback). Explain why a running process can lack a usable model. Show how versioned reference data keeps explanations and drift aligned with the model. Use the [performance report](performance_report.md) to discuss slower cold starts and the effect of concurrency.

## A short live demo

1. **Overview** — Identify where the largest volume of observed churn occurs.
2. **Retention** — Score the sample and shorten the queue to ten accounts. Explain one customer. These examples demonstrate the product and may overlap training.
3. **Model lab** — Set the research budget to 100. Compare 84 historical positives with about 27 expected at random and about 52 using the segment rule.
4. **Campaign simulator** — Change one assumption until the financial recommendation flips.
5. **Engineering** — Show the loaded version and name one reason to stop outreach, such as unexpected false positives in a subgroup.

Use the [captioned walkthrough](walkthrough.mp4) when a live environment is unavailable. The project has no verified campaign savings, production traffic or completed AWS deployment.
