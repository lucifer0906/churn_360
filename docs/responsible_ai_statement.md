# Responsible AI Statement

Churn360 is an educational customer-retention decision-support system. It estimates churn risk to help a person prioritize review or outreach. It must not automatically decide whether a customer receives service, a price, a contract, a benefit, or an adverse action.

## Explainability

The API offers local SHAP explanations for a requested customer prediction. Positive SHAP values increase the model's predicted churn probability; negative values decrease it. The values explain model behavior for that input, not cause-and-effect in the real world. They should be reviewed alongside customer context and business policy.

## Risks And Limitations

Incorrect predictions can waste retention effort, overlook customers who need support, or target customers inappropriately. Model performance can change as products, prices, and customer populations change. SHAP explanations can be unstable when data or models change and should not be treated as proof of a causal reason for churn.

No fairness or bias claim is made. Group-level performance and fairness evaluation would be required before any production use involving potentially sensitive outcomes.

## Privacy And Data Handling

The app sends only the requested model features to the local FastAPI service. Batch scoring retains `customerID` and `Churn` only in the downloadable output and does not submit them to the model. The application should not log full customer payloads. A real deployment needs access controls, encryption, retention limits, and organizational privacy review.

## Human Oversight

People remain responsible for deciding whether and how to act on a churn prediction. Retention actions should be reviewed for suitability, customer preference, and compliance. The console itself states: "Decision support, not an automatic decision."
