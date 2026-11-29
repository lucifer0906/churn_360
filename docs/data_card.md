# Churn360 Data Card

## Source And Scope

Churn360 uses the IBM Telco Customer Churn dataset supplied locally as `WA_Fn-UseC_-Telco-Customer-Churn.csv`. The verified local file contains 7,043 observations and 21 columns, including the identifier and target.

## Target And Features

- Target: `Churn`, a Yes/No indicator converted to 1/0 for training.
- Identifier: `customerID`, removed before model training and never sent to the model during batch scoring.
- Customer attributes: gender, senior-citizen status, partner and dependent status.
- Service attributes: phone, internet, security, backup, device protection, technical support, and streaming services.
- Account attributes: tenure, contract, paperless billing, payment method, monthly charges, and total charges.

The local file has 5,174 non-churn rows and 1,869 churn rows after target normalization.

## Processing

1. `customerID` is dropped for modeling.
2. `TotalCharges` is converted to numeric. The verified source file has 11 blank or non-numeric entries; they are imputed with the training-data median.
3. `Churn` is normalized from Yes/No to 1/0 and validated as binary.
4. `MonthlyChargesPerTenure` and `TenureGroup` are added.
5. The model pipeline handles numeric and categorical imputation and encoding.

The processed data has 22 columns: 21 modeling features including the two engineered features, plus `Churn`.

## Batch Input Handling

The Retention Console validates all 19 API input columns. It preserves optional `customerID` and `Churn` only as output metadata. Blank `TotalCharges` values in an uploaded batch use that uploaded file's median; a batch with every `TotalCharges` value blank is rejected.

## Limitations

- The data represents a historical public telecom dataset, not live customer behavior.
- Dataset collection methods, period, geography, and representativeness are not verified by this project.
- The target measures observed churn, not customer satisfaction or causal response to an intervention.
- The data may contain correlations with protected or sensitive attributes; this project has not completed fairness testing.

## Privacy

The source data is intended for educational use. In a real deployment, identifiers and customer inputs should be minimized, protected in transit and at rest, governed by retention policies, and excluded from logs unless there is a documented operational need.
