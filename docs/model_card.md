# Churn360 Model Card

## Overview

Churn360 predicts the probability that a telecom customer will churn. It is a decision-support tool for customer-retention teams, not an automated decision system.

## Problem And Intended Use

The model helps prioritize customer-retention outreach by estimating churn risk from customer service, contract, tenure, billing, and charge information. Appropriate uses include reviewing high-risk accounts, planning retention offers, and monitoring aggregate churn-risk patterns.

It must not be used as the sole basis for pricing, eligibility, account termination, employment, credit, insurance, or other high-impact decisions.

## Data And Training

- Dataset: IBM Telco Customer Churn dataset.
- Training data: 7,043 rows after loading; `customerID` is removed before training.
- Target: `Churn`, normalized from Yes/No to 1/0.
- Split: stratified 80/20 train/test split with random seed 42.
- Preprocessing: numeric median imputation and standard scaling; categorical most-frequent imputation and one-hot encoding.
- Engineered features: `MonthlyChargesPerTenure` and `TenureGroup`.

## Candidate Models And Selection

The training workflow evaluates Logistic Regression, Random Forest, and XGBoost in the same preprocessing pipeline. The saved training report selects the model with the highest validation F1 score. The registered serving alias is `models:/churn360-champion@champion` when the local MLflow registry is available.

## Saved Evaluation Results

The currently saved report identifies **Logistic Regression** as the best model:

| Metric | Value |
| --- | ---: |
| Accuracy | 0.7395 |
| Precision | 0.5061 |
| Recall | 0.7807 |
| F1 | 0.6141 |
| ROC-AUC | 0.8469 |

These are saved holdout metrics from `reports/training_results.csv`, not a guarantee of performance in another population or time period.

## Explainability

`POST /explain` uses a reproducible sample of up to 50 rows from the real training data as SHAP background data. It applies the fitted preprocessing pipeline, then uses SHAP's permutation explainer with the classifier's churn-probability output. This is model-agnostic and appropriate for the current Logistic Regression champion; it intentionally does not use `TreeExplainer`.

One-hot encoded contributions are grouped back to their source engineered feature. The endpoint returns the base probability, all grouped contributions, and top upward and downward contributors. Within a tolerance of `1e-6`, base probability plus all returned SHAP values reconstructs the predicted churn probability.

SHAP describes how this model used its inputs for one prediction. It does not establish causal relationships or validate a retention action.

## Limitations

- The dataset is a static public benchmark and may not represent a current organization or population.
- F1 was selected to balance precision and recall, but false positives and false negatives still occur.
- No fairness analysis across demographic or other groups has been completed.
- Local explanations depend on the current champion model and available background data.
- Input drift is monitored for `MonthlyCharges` and `tenure`, but drift detection is not automatic retraining.

## Model Version

Saved report run ID: `d3334d50ec184cd58834ba2388c52107`. The actual serving version is determined by the MLflow `champion` alias at runtime and should be verified through the API health endpoint.
