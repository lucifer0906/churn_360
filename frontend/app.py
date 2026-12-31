from __future__ import annotations
import hashlib
import sys

import json
import os
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import requests
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    # Works when tests import ``frontend.app`` from the project root.
    from frontend.utils import (
        ALLOWED_VALUES,
        FEATURE_COLUMNS,
        build_scored_csv,
        prepare_batch_records,
        read_uploaded_csv,
        risk_band,
    )
except ModuleNotFoundError as error:
    # Streamlit executes this file with ``frontend/`` as the import root.
    if error.name != "frontend":
        raise
    from utils import (
        ALLOWED_VALUES,
        FEATURE_COLUMNS,
        build_scored_csv,
        prepare_batch_records,
        read_uploaded_csv,
        risk_band,
    )


PROJECT_ROOT = Path(__file__).resolve().parents[1]
API_URL = os.getenv("CHURN360_API_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(page_title="Churn360 - Retention Console", page_icon="C", layout="wide")

st.markdown(
    """
    <style>
    .stApp { background: #101317; color: #edf2f7; }
    [data-testid="stSidebar"] { background: #171c22; border-right: 1px solid #2c3440; }
    .block-container { max-width: 1280px; padding-top: 2rem; padding-bottom: 2.5rem; }
    .metric-card { background: #1a2028; border: 1px solid #303a46; border-radius: 8px;
                   padding: 1.05rem 1.2rem; min-height: 112px; }
    .metric-label { color: #9aa8b8; font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.06em; }
    .metric-value { color: #f8fafc; font-size: 1.65rem; font-weight: 700; margin-top: .25rem; }
    .risk-low { color: #5ee8a5; } .risk-medium { color: #f6c75b; } .risk-high { color: #ff6b6b; }
    .subtle { color: #9aa8b8; }
    .stButton > button { border-radius: 6px; border: 1px solid #3b82f6; }
    </style>
    """,
    unsafe_allow_html=True,
)


DEFAULT_CUSTOMER = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 70.35,
    "TotalCharges": 845.5,
}
LOYAL_CUSTOMER = {
    **DEFAULT_CUSTOMER,
    "tenure": 60,
    "Contract": "Two year",
    "MonthlyCharges": 45.0,
    "TotalCharges": 2700.0,
    "InternetService": "DSL",
    "PaymentMethod": "Credit card (automatic)",
    "Partner": "Yes",
    "Dependents": "Yes",
    "OnlineSecurity": "Yes",
    "TechSupport": "Yes",
}
RISKY_CUSTOMER = {
    **DEFAULT_CUSTOMER,
    "tenure": 2,
    "Contract": "Month-to-month",
    "MonthlyCharges": 105.0,
    "TotalCharges": 210.0,
    "InternetService": "Fiber optic",
    "PaymentMethod": "Electronic check",
    "Partner": "No",
    "Dependents": "No",
    "OnlineSecurity": "No",
    "TechSupport": "No",
}


def set_customer(preset: dict[str, Any]) -> None:
    st.session_state.update(preset)
    st.session_state["senior_checkbox"] = bool(preset["SeniorCitizen"])
    st.session_state.pop("last_prediction", None)
    st.session_state.pop("last_prediction_payload", None)
    st.session_state.pop("last_explanation", None)


def current_customer() -> dict[str, Any]:
    return {
        column: st.session_state.get(column, DEFAULT_CUSTOMER[column]) for column in FEATURE_COLUMNS
    }


def call_api(path: str, payload: Any) -> requests.Response:
    return requests.post(f"{API_URL}{path}", json=payload, timeout=30)


def api_error(response: requests.Response) -> str:
    try:
        detail = response.json().get("detail", response.text)
    except ValueError:
        detail = response.text
    return str(detail)


def show_explanation(explanation: dict[str, Any]) -> None:
    increasing = explanation.get("top_increasing", [])
    decreasing = explanation.get("top_decreasing", [])
    st.caption(
        "SHAP values describe how individual model inputs contribute to this prediction. "
        "They do not establish causation."
    )

    summary_columns = st.columns(2)
    with summary_columns[0]:
        st.markdown("**Increasing churn probability**")
        if increasing:
            for item in increasing:
                st.markdown(
                    f"<span class='risk-high'>{item['feature']}</span>: "
                    f"`{item['shap_value']:+.4f}`",
                    unsafe_allow_html=True,
                )
        else:
            st.caption("No material upward contributions were returned.")
    with summary_columns[1]:
        st.markdown("**Decreasing churn probability**")
        if decreasing:
            for item in decreasing:
                st.markdown(
                    f"<span class='risk-low'>{item['feature']}</span>: `{item['shap_value']:+.4f}`",
                    unsafe_allow_html=True,
                )
        else:
            st.caption("No material downward contributions were returned.")

    contributions = explanation.get("features", [])
    if not contributions:
        st.warning("The API did not return feature contributions.")
        return

    chart_data = pd.DataFrame(contributions).head(10)
    chart = (
        alt.Chart(chart_data)
        .mark_bar()
        .encode(
            x=alt.X("shap_value:Q", title="SHAP contribution to churn probability"),
            y=alt.Y("feature:N", sort="-x", title=None),
            color=alt.Color(
                "impact:N",
                scale=alt.Scale(
                    domain=["increases_churn", "decreases_churn", "neutral"],
                    range=["#ff6b6b", "#5ee8a5", "#9aa8b8"],
                ),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("feature:N", title="Feature"),
                alt.Tooltip("value:N", title="Customer value"),
                alt.Tooltip("shap_value:Q", title="SHAP value", format="+.4f"),
            ],
        )
        .properties(height=max(220, len(chart_data) * 30))
    )
    st.altair_chart(chart, use_container_width=True)

    leading_up = increasing[0]["feature"] if increasing else None
    leading_down = decreasing[0]["feature"] if decreasing else None
    if leading_up and leading_down:
        st.write(
            f"For this customer, **{leading_up}** is the strongest upward contributor, "
            f"while **{leading_down}** is the strongest downward contributor."
        )
    elif leading_up:
        st.write(f"For this customer, **{leading_up}** is the strongest upward contributor.")
    elif leading_down:
        st.write(f"For this customer, **{leading_down}** is the strongest downward contributor.")


def show_result(result: dict[str, Any], customer: dict[str, Any]) -> None:
    probability = float(result["churn_probability"])
    band = risk_band(probability)
    actions = {
        "Low": "Continue normal customer engagement.",
        "Medium": "Consider a retention offer or customer check-in.",
        "High": "Prioritize a retention call or personalized offer.",
    }
    columns = st.columns(3)
    columns[0].markdown(
        f'<div class="metric-card"><div class="metric-label">Risk score</div><div class="metric-value">{probability:.1%}</div></div>',
        unsafe_allow_html=True,
    )
    columns[1].markdown(
        f'<div class="metric-card"><div class="metric-label">Prediction</div><div class="metric-value">{result["churn_label"]}</div></div>',
        unsafe_allow_html=True,
    )
    columns[2].markdown(
        f'<div class="metric-card"><div class="metric-label">Risk category</div><div class="metric-value risk-{band.lower()}">{band}</div></div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Illustrative demo thresholds: Low below 30%, Medium 30% to below 60%, High 60% and above."
    )
    st.info(
        f"Suggested retention action: {actions[band]} This is business guidance based on the risk band, not an ML recommendation."
    )
    with st.expander("Why this prediction?"):
        if st.button("Explain This Prediction", key="explain_prediction", use_container_width=True):
            with st.spinner("Calculating SHAP contributions from the champion model..."):
                try:
                    response = call_api("/explain", customer)
                    if response.status_code != 200:
                        st.error(f"Explanation was not available: {api_error(response)}")
                    else:
                        if response.json()["run_id"] == result["run_id"]:
                            st.session_state["last_explanation"] = response.json()
                        else:
                            st.warning("Model changed. Score the customer again.")
                except requests.RequestException as exc:
                    st.error(f"Could not reach the API at {API_URL}. ({exc})")
        if explanation := st.session_state.get("last_explanation"):
            show_explanation(explanation)


def check_customer_page() -> None:
    st.title("Check a Customer")
    st.caption("Evaluate a customer using the current Churn360 champion model.")
    preset_columns = st.columns(2)
    if preset_columns[0].button("Loyal Customer", use_container_width=True):
        set_customer(LOYAL_CUSTOMER)
        st.rerun()
    if preset_columns[1].button("Risky Customer", use_container_width=True):
        set_customer(RISKY_CUSTOMER)
        st.rerun()

    with st.container():
        primary_left, primary_right = st.columns(2)
        with primary_left:
            st.number_input("Tenure (months)", min_value=0, max_value=72, key="tenure")
            st.selectbox("Contract type", sorted(ALLOWED_VALUES["Contract"]), key="Contract")
            st.number_input("Monthly charges", min_value=0.0, step=1.0, key="MonthlyCharges")
        with primary_right:
            st.selectbox(
                "Internet service", sorted(ALLOWED_VALUES["InternetService"]), key="InternetService"
            )
            st.selectbox(
                "Payment method", sorted(ALLOWED_VALUES["PaymentMethod"]), key="PaymentMethod"
            )
            st.number_input("Total charges", min_value=0.0, step=1.0, key="TotalCharges")
        with st.expander("Advanced Customer Details"):
            left, right = st.columns(2)
            with left:
                st.selectbox("Gender", sorted(ALLOWED_VALUES["gender"]), key="gender")
                st.checkbox(
                    "Senior citizen",
                    key="senior_checkbox",
                    value=bool(st.session_state.get("SeniorCitizen", 0)),
                )
                st.selectbox("Partner", sorted(ALLOWED_VALUES["Partner"]), key="Partner")
                st.selectbox("Dependents", sorted(ALLOWED_VALUES["Dependents"]), key="Dependents")
                st.selectbox(
                    "Phone service", sorted(ALLOWED_VALUES["PhoneService"]), key="PhoneService"
                )
                st.selectbox(
                    "Multiple lines", sorted(ALLOWED_VALUES["MultipleLines"]), key="MultipleLines"
                )
                st.selectbox(
                    "Online security",
                    sorted(ALLOWED_VALUES["OnlineSecurity"]),
                    key="OnlineSecurity",
                )
                st.selectbox(
                    "Online backup", sorted(ALLOWED_VALUES["OnlineBackup"]), key="OnlineBackup"
                )
            with right:
                st.selectbox(
                    "Device protection",
                    sorted(ALLOWED_VALUES["DeviceProtection"]),
                    key="DeviceProtection",
                )
                st.selectbox(
                    "Tech support", sorted(ALLOWED_VALUES["TechSupport"]), key="TechSupport"
                )
                st.selectbox(
                    "Streaming TV", sorted(ALLOWED_VALUES["StreamingTV"]), key="StreamingTV"
                )
                st.selectbox(
                    "Streaming movies",
                    sorted(ALLOWED_VALUES["StreamingMovies"]),
                    key="StreamingMovies",
                )
                st.selectbox(
                    "Paperless billing",
                    sorted(ALLOWED_VALUES["PaperlessBilling"]),
                    key="PaperlessBilling",
                )
        submitted = st.button("Predict churn risk", type="primary", use_container_width=True)

    customer = current_customer()
    customer["SeniorCitizen"] = int(st.session_state.get("senior_checkbox", False))
    if submitted or customer != st.session_state.get("last_prediction_payload"):
        for key in ("last_prediction", "last_prediction_payload", "last_explanation"):
            st.session_state.pop(key, None)
    if submitted:
        with st.spinner("Checking the champion model..."):
            try:
                response = call_api("/predict", customer)
                if response.status_code != 200:
                    st.error(f"Prediction was not accepted: {api_error(response)}")
                else:
                    st.session_state["last_prediction"] = response.json()
                    st.session_state["last_prediction_payload"] = customer
                    st.session_state.pop("last_explanation", None)
            except requests.RequestException as exc:
                st.error(
                    f"Could not reach the API at {API_URL}. Start the backend and try again. ({exc})"
                )
    if result := st.session_state.get("last_prediction"):
        st.subheader("Prediction result")
        st.caption(f"Version {result['model_version']} · Run {result['run_id']}")
        show_result(result, st.session_state.get("last_prediction_payload", customer))
    st.caption("Decision support, not an automatic decision.")


def batch_scoring_page() -> None:
    st.title("Batch Scoring")
    st.caption(
        "Upload IBM Telco-style customer records. `customerID` and `Churn` are retained as metadata and never sent to the model."
    )
    st.download_button(
        "Example CSV",
        pd.DataFrame([LOYAL_CUSTOMER, RISKY_CUSTOMER]).to_csv(index=False),
        "sample.csv",
        "text/csv",
    )
    uploaded_file = st.file_uploader("Customer CSV", type=["csv"])
    fingerprint = hashlib.sha256(uploaded_file.getvalue()).hexdigest() if uploaded_file else None
    if st.session_state.get("fingerprint") != fingerprint:
        st.session_state.pop("batch_results", None)
        st.session_state["fingerprint"] = fingerprint
    if not uploaded_file:
        return
    try:
        original = read_uploaded_csv(uploaded_file)
        records = prepare_batch_records(original)
    except ValueError as exc:
        st.error(str(exc))
        return
    st.success(
        f"Validated {len(records):,} customer records. Blank TotalCharges values use the training median."
    )
    st.dataframe(original.head(20), use_container_width=True)
    if st.button("Score customer batch", type="primary"):
        st.session_state.pop("batch_results", None)
        with st.spinner("Scoring customers through FastAPI..."):
            try:
                response = call_api("/predict/batch", records.to_dict(orient="records"))
                if response.status_code != 200:
                    st.error(f"Batch prediction was not accepted: {api_error(response)}")
                    return
                st.session_state["batch_results"] = build_scored_csv(original, response.json())
            except requests.RequestException as exc:
                st.error(f"Could not reach the API at {API_URL}. ({exc})")
                return
    scored = st.session_state.get("batch_results")
    if isinstance(scored, pd.DataFrame):
        high_risk_arr = scored["risk_band"] == "High"
        annual_charges = float(scored.loc[high_risk_arr, "MonthlyCharges"].sum() * 12)
        metric_columns = st.columns(3)
        metric_columns[0].metric("Customers scored", f"{len(scored):,}")
        metric_columns[1].metric("High-risk customers", f"{int(high_risk_arr.sum()):,}")
        metric_columns[2].metric(
            "Estimated annual recurring charges of high-risk customers", f"${annual_charges:,.0f}"
        )
        st.caption(
            "Estimate only; this is not actual revenue, profit, or guaranteed recoverable revenue."
        )
        st.subheader("Top 10 highest-risk customers")
        st.dataframe(scored.head(10), use_container_width=True)
        st.subheader("All scored customers")
        st.dataframe(scored, use_container_width=True)
        st.download_button(
            "Download scored CSV",
            data=scored.to_csv(index=False).encode("utf-8"),
            file_name="churn360_scored_customers.csv",
            mime="text/csv",
        )


def load_training_reports() -> tuple[dict[str, Any] | None, pd.DataFrame | None]:
    best_path = PROJECT_ROOT / "reports" / "best_model.json"
    results_path = PROJECT_ROOT / "reports" / "training_results.csv"
    best = None
    results = None
    try:
        if best_path.exists():
            best = json.loads(best_path.read_text(encoding="utf-8"))
        if results_path.exists():
            results = pd.read_csv(results_path)
    except (OSError, ValueError) as exc:
        st.warning(f"Could not read training reports: {exc}")
    return best, results


def system_monitoring_page() -> None:
    st.title("System & Monitoring")
    st.caption("Operational overview for the local Churn360 presentation stack.")
    try:
        health_response = requests.get(f"{API_URL}/health", timeout=5)
        health = health_response.json() if health_response.status_code == 200 else None
    except requests.RequestException:
        health = None
    _, results = load_training_reports()
    try:
        best = requests.get(f"{API_URL}/model/info", timeout=5).raise_for_status().json()
    except requests.RequestException:
        best = None
    f1 = best.get("f1") if best else None
    roc_auc = best.get("roc_auc") if best else None
    cards = st.columns(5)
    cards[0].metric("API connection", "Connected" if health else "Unavailable")
    cards[1].metric("Model version", best["version"] if best else "Not ready")
    cards[2].metric(
        "Model name", best.get("model", "Report unavailable") if best else "Report unavailable"
    )
    cards[3].metric(
        "Training report F1", f"{f1:.3f}" if isinstance(f1, (int, float)) else "Unavailable"
    )
    cards[4].metric(
        "Training report ROC-AUC",
        f"{roc_auc:.3f}" if isinstance(roc_auc, (int, float)) else "Unavailable",
    )
    st.caption(
        "Training report metrics are local report values and may not represent the currently deployed registry version."
    )
    if results is not None:
        with st.expander("Training model comparison"):
            st.dataframe(results, use_container_width=True)
    st.subheader("Quick links")
    st.markdown(
        "[FastAPI Swagger](http://localhost:8000/docs)  |  [MLflow](http://localhost:5000)  |  [Airflow](http://localhost:8080)  |  [Grafana](http://localhost:3000)"
    )
    st.subheader("Local explainability")
    st.caption(
        "The Check a Customer page can request a local SHAP explanation from FastAPI. "
        "It is calculated only when requested and does not affect normal predictions or batch scoring."
    )
    st.subheader("Drift simulator")
    shift = st.slider(
        "MonthlyCharges upward shift", min_value=40, max_value=250, value=140, step=10
    )
    st.caption("The monitor uses a rolling 20-input window and flags PSI at 0.2 or above.")
    if st.button("Simulate Data Drift", type="primary"):
        shifted_customer = {
            **LOYAL_CUSTOMER,
            "MonthlyCharges": float(110 + shift),
            "TotalCharges": float((110 + shift) * 72),
        }
        successful = 0
        progress = st.progress(0)
        for index in range(25):
            try:
                response = call_api("/predict", shifted_customer)
                successful += int(response.status_code == 200)
            except requests.RequestException:
                break
            progress.progress((index + 1) / 25)
        if successful:
            st.success(
                f"Sent {successful} of 25 shifted prediction requests. Open Grafana to inspect drift metrics."
            )
        else:
            st.error(f"No drift requests reached the API at {API_URL}.")


def main() -> None:
    for key, value in DEFAULT_CUSTOMER.items():
        st.session_state.setdefault(key, value)
    st.session_state.setdefault("senior_checkbox", bool(DEFAULT_CUSTOMER["SeniorCitizen"]))
    with st.sidebar:
        st.title("Churn360")
        st.caption("Retention Console")
        page = st.radio(
            "Navigate",
            ["Check a Customer", "Batch Scoring", "System & Monitoring"],
            label_visibility="collapsed",
        )
        st.divider()
        st.caption(f"Backend: {API_URL}")
    if page == "Check a Customer":
        check_customer_page()
    elif page == "Batch Scoring":
        batch_scoring_page()
    else:
        system_monitoring_page()


if __name__ == "__main__":
    main()
