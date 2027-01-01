# Churn360 model card

## Serving release

The demo chooses the highest validation F1 among balanced Logistic Regression, Random Forest and XGBoost on one stratified 80/20 split (seed 42). It requires F1 ≥ 0.60 before promotion. On the audited run Logistic Regression scored 0.6155 F1, 0.5069 precision, 0.7834 recall and 0.8469 ROC-AUC. This split selects the model and is **not an independent test**. Scores may be inflated by class weighting. Treat them as ranking signals. Never use them as the likelihood of a successful intervention.

The pipeline fits numeric imputation and scaling on training observations. Categorical mode imputation and one-hot encoding also fit only on training observations. The local SHAP endpoint groups encoded contributions and checks that the base plus contributions reconstructs the score within 1e-6. It uses 50 training references packaged with the run. Correlated inputs, dependent features and a small permutation budget can affect attribution. SHAP describes behavior, not causes. Query /model/info for the served run and version.

## Separate research challenger

The [decision notebook](../notebooks/03_model_decisions.ipynb) reads the [study outputs](../reports/study). A seed-731 split reserved 1,409 rows throughout this experiment. Fivefold development predictions selected the lowest Brier loss among native logistic pipelines. Sigmoid calibration was a benchmark only. A threshold grid minimized FP + 3 × FN, an illustrative loss. The unweighted C=1 challenger achieved test ROC-AUC 0.8547, Brier 0.1315 and average precision 0.6744. The percentile ROC-AUC interval 0.8305–0.8775 uses 500 resamples of fixed test predictions. It omits uncertainty from fitting and model choice.

This same historical dataset informed earlier analysis. External and future validation are missing. At the selected 0.24 cutoff, senior non-churners received more false positives proportionally than other non-churners (56.6% vs 26.2%). Investigate differences under the actual contact policy. No fairness guarantee is justified. The study never writes to the registry. Both workflows support human review only.
