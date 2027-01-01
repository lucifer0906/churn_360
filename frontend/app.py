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
from frontend.utils import (
    ALLOWED_VALUES,
    FEATURE_COLUMNS,
    build_scored_csv,
    bind_batch,
    prepare_batch_records,
    read_uploaded_csv,
    risk_band,
)
from frontend import views
from src.data.schema import EXAMPLE, INTERNET_ADDONS
from src.config import STATE

PROJECT_ROOT = Path(__file__).resolve().parents[1]
API_URL = os.getenv("CHURN360_API_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(page_title="Churn360 - Retention Console", page_icon="C", layout="wide")

st.html(Path(__file__).with_name("style.css"))

DEFAULT_CUSTOMER = EXAMPLE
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
    return requests.post(f"{API_URL}{path}", json=payload, timeout=90, headers={"X-Demo": "true"})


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
    chart_data["value"] = chart_data["value"].astype(str)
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
    st.altair_chart(chart, width="stretch")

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
        f"{actions[band]} This suggestion uses the illustrative risk band. Review customer preferences first."
    )
    with st.expander("Why this prediction?"):
        if st.button("Explain This Prediction", key="explain_prediction", width="stretch"):
            st.session_state.pop("last_explanation", None)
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
    st.subheader("Customer assessment")
    st.caption("Evaluate a customer using the current Churn360 champion model.")
    preset_columns = st.columns(2)
    if preset_columns[0].button("Loyal Customer", width="stretch"):
        set_customer(LOYAL_CUSTOMER)
        st.rerun()
    if preset_columns[1].button("Risky Customer", width="stretch"):
        set_customer(RISKY_CUSTOMER)
        st.rerun()

    def dependent_field(name, label, service, unavailable):
        disabled = st.session_state[service] == "No"
        options = [unavailable] if disabled else ["No", "Yes"]
        if st.session_state.get(name) not in options:
            st.session_state[name] = options[0]
        st.selectbox(label, options, key=name, disabled=disabled)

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
                )
                st.selectbox("Partner", sorted(ALLOWED_VALUES["Partner"]), key="Partner")
                st.selectbox("Dependents", sorted(ALLOWED_VALUES["Dependents"]), key="Dependents")
                st.selectbox(
                    "Phone service", sorted(ALLOWED_VALUES["PhoneService"]), key="PhoneService"
                )
                dependent_field(
                    "MultipleLines", "Multiple lines", "PhoneService", "No phone service"
                )
                for key, label in zip(INTERNET_ADDONS[:2], ["Online security", "Online backup"]):
                    dependent_field(key, label, "InternetService", "No internet service")
            with right:
                for key, label in zip(
                    INTERNET_ADDONS[2:],
                    ["Device protection", "Tech support", "Streaming TV", "Streaming movies"],
                ):
                    dependent_field(key, label, "InternetService", "No internet service")
                st.selectbox(
                    "Paperless billing",
                    sorted(ALLOWED_VALUES["PaperlessBilling"]),
                    key="PaperlessBilling",
                )
        submitted = st.button("Predict churn risk", type="primary", width="stretch")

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
    st.subheader("Review queue")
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
    demo = not uploaded_file
    examples = views.dataset() if demo else None
    fingerprint = (
        "sample-" + examples.snapshot_id.iloc[0]
        if demo
        else hashlib.sha256(uploaded_file.getvalue()).hexdigest()
    )
    bind_batch(st.session_state, fingerprint)
    if demo:
        st.caption(
            "Try 100 historical examples or upload a file. Demo rows may overlap training data."
        )
    try:
        original = (
            read_uploaded_csv(uploaded_file)
            if uploaded_file
            else examples.head(100)[["customerID", *FEATURE_COLUMNS]]
        )
        records = prepare_batch_records(original)
    except ValueError as exc:
        st.error(str(exc))
        return
    st.success(
        f"Validated {len(records):,} customer records. Blank TotalCharges values use the training median."
    )
    with st.expander("Preview input records"):
        st.dataframe(original.head(20), width="stretch")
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
        annual_charges = float(
            pd.to_numeric(scored.loc[high_risk_arr, "MonthlyCharges"]).sum() * 12
        )
        metric_columns = st.columns(3)
        metric_columns[0].metric("Customers scored", f"{len(scored):,}")
        metric_columns[1].metric("High-risk customers", f"{int(high_risk_arr.sum()):,}")
        metric_columns[2].metric("Annualized bills", f"${annual_charges:,.0f}")
        st.caption(
            "Annualized bills equal twelve months of charges for high-risk accounts. Actual recovery is unknown."
        )
        cap = st.number_input("Review capacity", 1, len(scored), min(10, len(scored)))
        threshold = st.slider("Minimum risk score", 0, 100, 30)
        queue = scored[scored.churn_probability >= threshold / 100].head(cap)
        st.subheader(f"Prioritized queue · {len(queue)} accounts")
        visible = [
            "customerID",
            "risk_band",
            "churn_probability",
            "Contract",
            "tenure",
            "MonthlyCharges",
            "InternetService",
        ]
        st.dataframe(
            queue[[c for c in visible if c in queue]].rename(
                columns={
                    "churn_probability": "Risk score",
                    "risk_band": "Band",
                    "MonthlyCharges": "Bill ($)",
                    "InternetService": "Internet",
                    "tenure": "Months",
                }
            ),
            hide_index=True,
            width="stretch",
            column_config={
                "Risk score": st.column_config.ProgressColumn(
                    format="%.3f", min_value=0, max_value=1
                )
            },
        )
        st.caption(
            f"Scored with version {scored.iloc[0]['model_version']} · Run {scored.iloc[0]['run_id']}"
        )
        st.download_button("Download queue", queue.to_csv(index=False), "queue.csv")
        if len(queue):
            index = st.selectbox(
                "Account to explain",
                queue.index,
                format_func=lambda i: str(queue.loc[i].get("customerID", f"Rank {i + 1}")),
            )
            if st.button("Explain selected account"):
                try:
                    row = prepare_batch_records(queue.loc[[index], FEATURE_COLUMNS]).to_dict(
                        "records"
                    )[0]
                    response = call_api("/explain", row)
                    response.raise_for_status()
                    result = response.json()
                    if result["run_id"] == queue.loc[index, "run_id"]:
                        show_explanation(result)
                    else:
                        st.warning("Model changed. Score the batch again.")
                except requests.RequestException:
                    st.error("Explanation unavailable.")
        st.subheader("All scored customers")
        st.dataframe(scored, width="stretch")
        st.download_button(
            "Download scored CSV",
            data=scored.to_csv(index=False).encode("utf-8"),
            file_name="churn360_scored_customers.csv",
            mime="text/csv",
        )


def load_training_reports() -> tuple[dict[str, Any] | None, pd.DataFrame | None]:
    best_path = PROJECT_ROOT / "reports" / "best_model.json"
    results_path = STATE / "training_results.csv"
    if not results_path.exists():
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
    views.header("Engineering", "System health", "Check the serving release and data pipeline.")
    if (STATE / "customers.duckdb").exists():
        data = views.dataset()
        with st.expander("Pipeline and data quality"):
            st.code(data.snapshot_id.iloc[0])
            st.write("Validated source → Parquet → DuckDB → Segment summaries")
            st.json(
                json.loads(
                    (STATE / "snapshots" / data.snapshot_id.iloc[0] / "quality.json").read_text()
                )
            )
    st.caption("Operational overview for the local Churn360 presentation stack.")
    try:
        health_response = requests.get(f"{API_URL}/health", timeout=5)
        health = health_response.json() if health_response.status_code == 200 else None
    except requests.RequestException:
        health = None
    _, results = load_training_reports()
    try:
        response = requests.get(f"{API_URL}/model/info", timeout=5)
        response.raise_for_status()
        best = response.json()
    except requests.RequestException:
        best = None
    f1 = best.get("f1") if best else None
    roc_auc = best.get("roc_auc") if best else None
    views.metrics(
        [
            ("API", "Online" if health else "Offline", "Process health"),
            ("Model version", best["version"] if best else "Unavailable", "Loaded release"),
            ("F1", f"{f1:.3f}" if f1 is not None else "—", "Selection split"),
            ("ROC-AUC", f"{roc_auc:.3f}" if roc_auc is not None else "—", "Selection split"),
        ]
    )
    if best:
        st.caption(f"Serving {best['model']} · Run {best['run_id']}")
    if results is not None:
        with st.expander("Training model comparison"):
            if best and best["run_id"] not in results.run_id.values:
                st.caption("This saved comparison comes from a different training run.")
            st.dataframe(results, width="stretch")
    with st.expander("Local development links"):
        st.caption("These links work on the machine running the corresponding services.")
        st.markdown(
            f"[Swagger]({API_URL}/docs) · [MLflow](http://localhost:5000) · [Airflow](http://localhost:8080) · [Grafana](http://localhost:3000)"
        )
    st.subheader("Drift simulator")
    shift = st.slider(
        "MonthlyCharges upward shift", min_value=40, max_value=250, value=140, step=10
    )
    st.caption(
        "200 recent API inputs · PSI alert at 0.15. The simulation below is isolated from live traffic."
    )
    if st.button("Simulate Data Drift", type="primary"):
        from src.monitoring.drift import psi

        if not best or not (STATE / best["run_id"] / "baseline.json").exists():
            st.warning("Local training baseline unavailable.")
            return
        ref = json.loads((STATE / best["run_id"] / "baseline.json").read_text())["MonthlyCharges"]
        import numpy as np

        sample = views.dataset().MonthlyCharges.sample(200, random_state=42) + shift
        actual = np.histogram(sample, [-np.inf, *ref["edges"], np.inf])[0]
        value = psi(ref["counts"], actual)
        st.metric("Simulated PSI", f"{value:.3f}")
        st.write("Alert threshold exceeded" if value >= 0.15 else "Within threshold")


def main() -> None:
    for key, value in DEFAULT_CUSTOMER.items():
        st.session_state.setdefault(key, value)
    st.session_state.setdefault("senior_checkbox", bool(DEFAULT_CUSTOMER["SeniorCitizen"]))

    with st.sidebar:
        st.html(
            '<div class="brand"><i class="emblem"></i><div>Churn<span>360</span></div></div><div class="sidetag">Retention workspace</div>'
        )
        page = st.radio(
            "Navigate",
            ["Overview", "Analytics", "Retention", "Model lab", "Engineering"],
            label_visibility="collapsed",
        )
        st.html(
            '<div class="source"><b>IBM Telco</b><br>Historical benchmark<br>Human review required</div>'
        )
    if page == "Overview":
        views.overview()
    elif page == "Analytics":
        views.analytics()
    elif page == "Retention":
        views.header(
            "Retention",
            "Plan outreach",
            "Rank accounts, inspect a score or test the economics of a campaign.",
            "Decision support",
        )
        task = st.radio(
            "Workflow",
            ["Review queue", "Single customer", "Campaign simulator"],
            horizontal=True,
            label_visibility="collapsed",
        )
        if task == "Single customer":
            check_customer_page()
        elif task == "Review queue":
            batch_scoring_page()
        else:
            views.campaign()
    elif page == "Model lab":
        views.research()
    else:
        system_monitoring_page()


if __name__ == "__main__":
    main()
