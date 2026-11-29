# Churn360 Performance Report

## Model Evaluation

The saved training report evaluates each candidate on the same stratified holdout set. Churn360 selects the champion by validation F1 score.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.7395 | 0.5061 | 0.7807 | 0.6141 | 0.8469 |
| XGBoost | 0.8034 | 0.6622 | 0.5294 | 0.5884 | 0.8397 |
| Random Forest | 0.7850 | 0.6291 | 0.4626 | 0.5331 | 0.8249 |

The selected model is Logistic Regression because its F1 score is highest in the saved report. The higher recall means it identifies more observed churners, while the lower precision means some customers predicted to churn will not churn.

## Serving Measurements

| Measurement | Status |
| --- | --- |
| API latency | Pending formal measurement |
| p95 API latency | Pending formal measurement |
| Throughput | Pending formal measurement |
| Error rate | Pending production-like measurement |

Prometheus and Grafana are configured to observe request rate, p95 prediction latency, and error rate when the monitoring profile is running. No numerical serving performance claim is made until an explicit measurement run is recorded.

## Drift Monitoring

The API observes `MonthlyCharges` and `tenure` over a rolling window of 20 successful prediction inputs. It calculates Population Stability Index (PSI) relative to the local training distribution and flags drift when PSI is at least 0.2. This is an operational signal, not proof that predictive performance has degraded.

## Explainability Verification

The SHAP endpoint tests that grouped SHAP contributions plus the base probability reconstruct the returned churn probability within `1e-6`. Explanations are calculated only when requested and do not add latency to ordinary `/predict` or `/predict/batch` requests.
