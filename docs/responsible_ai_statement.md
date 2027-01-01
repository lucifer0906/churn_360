# Responsible AI Statement

Churn360 is an educational customer-retention decision-support system. It estimates churn risk to help a person prioritize review or outreach. It must not automatically decide whether a customer receives service, a price, a contract, a benefit, or an adverse action.

## Explainability

The API offers local SHAP explanations for a requested customer prediction. Positive SHAP values increase the model's predicted churn probability. Negative values decrease it. The values describe how the model scored that input. They cannot identify a causal effect. They should be reviewed alongside customer context and business policy.

## Risks And Limitations

Incorrect predictions can waste retention effort, overlook customers who need support, or target customers inappropriately. Model performance can change as products, prices, and customer populations change. SHAP explanations can be unstable when data or models change and should not be treated as proof of a causal reason for churn.

At the separate research model’s 0.24 cutoff, 73 of 129 senior non-churners (56.6%) and 237 of 906 other non-churners (26.2%) received false positives. These [subgroup counts](../reports/study/subgroups.csv) describe one historical split. A top-100 queue uses a different rule. Before any pilot, examine selection rates, false positives and contact burden at the intended capacity, review consent, and track complaints and opt-outs by group. No fairness guarantee is justified.

## Privacy And Data Handling

The app sends only the requested model features to the local FastAPI service. Batch scoring retains `customerID` and `Churn` as metadata in the interface and downloads and does not submit them to the model. The application should not log full customer payloads. A real deployment needs access controls, encryption, retention limits, and organizational privacy review.

## Human Oversight

People remain responsible for deciding whether and how to act on a churn prediction. Retention actions should be reviewed for suitability, customer preference, and compliance. The console leaves the decision with the reviewer.
