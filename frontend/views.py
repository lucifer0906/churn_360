from html import escape
import json
import altair as alt
import pandas as pd
import streamlit as st
from src.config import PROJECT_ROOT, STATE
from src.analytics.report import population
from frontend.utils import scenario

STUDY = PROJECT_ROOT / "reports/study"


def header(tag, title, desc, label="IBM Telco · Historical snapshot"):
    st.html(f"""<div class="hero"><div><div class="kicker">{tag}</div><h1>{title}</h1>
    <div class="lede">{desc}</div></div><span class="pill">{label}</span></div>""")


def metrics(rows):
    st.html(
        '<div class="metrics">'
        + "".join(
            f'<div class="metric-card {"accent" if i == 0 else ""}"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="note">{note}</div></div>'
            for i, (label, value, note) in enumerate(rows)
        )
        + "</div>"
    )


def dataset():
    if not (STATE / "customers.duckdb").exists():
        st.info("Run python scripts/bootstrap.py to load the public snapshot.")
        st.stop()
    return population()


def overview():
    data = dataset()
    header("Overview", "Retention overview", "Where is customer churn concentrated?")
    c1, c2, c3 = st.columns([2, 2, 1], vertical_alignment="bottom")
    service = c1.selectbox(
        "Internet service", ["All services", *sorted(data.InternetService.unique())]
    )
    period = c2.selectbox("Tenure in months", ["All tenures", *sorted(data.tenure_band.unique())])
    if service != "All services":
        data = data[data.InternetService.eq(service)]
    if period != "All tenures":
        data = data[data.tenure_band.eq(period)]
    c3.download_button(
        "Export summary",
        data.groupby("Contract").churned.agg(["size", "sum", "mean"]).to_csv(),
        "contracts.csv",
        mime="text/csv",
        width="stretch",
    )
    n = len(data)
    if not n:
        st.info("No accounts match these filters. Select another service or tenure range.")
        return
    churn = int(data.churned.sum())
    amount = data.MonthlyCharges.dot(data.churned)
    metrics(
        [
            ("Churn share", f"{churn / n:.2%}", "Observed in selection"),
            ("Customers", f"{n:,}", "Unique accounts"),
            ("Churned", f"{churn:,}", f"{n - churn:,} stayed"),
            ("Churner bills", f"${amount:,.0f}", "Monthly charges"),
        ]
    )
    plans = (
        data.groupby("Contract")
        .churned.agg(["size", "mean", "sum"])
        .sort_values("mean", ascending=False)
    )
    left = right = mix = ""
    for (name, row), color in zip(plans.iterrows(), ["#087a6c", "#6daea1", "#cf8743"]):
        pct = row["mean"]
        share = row["sum"] / max(churn, 1)
        left += f'<div class="bars"><span>{escape(name)}</span><div class="track"><i style="width:{pct * 100:.2f}%"></i></div><b>{pct:.1%}</b></div>'
        mix += f'<span style="background:{color};flex:{share}"></span>'
        right += f'<div class="legendrow"><span class="dot" style="background:{color}"></span>{escape(name)}<b>{int(row["sum"]):,}</b><span class="note">{share:.1%}</span></div>'
    st.html(f"""<div class="compare"><section class="panel"><h3>Churn rate by contract</h3>
    <div class="note">Share of each plan’s customers who churned</div>{left}
    <div class="note">Each track represents 100% of that plan.</div></section>
    <section class="panel"><h3>Share of all churners</h3><div class="note">Distribution of {churn:,} churned accounts by plan</div>
    <div class="mix">{mix}</div>{right}</section></div>""")
    if not churn:
        st.info("No churners in this selection.")
        return
    group = (
        data.groupby(["Contract", "tenure_band"])
        .churned.agg(["size", "sum"])
        .sort_values("sum", ascending=False)
    )
    contract, band = group.index[0]
    top = int(group.iloc[0]["sum"])
    st.html(
        f'<div class="insight"><strong>Largest group to investigate</strong><br>{escape(contract)} customers with {band} months of service account for <b>{top:,} of {churn:,} churners ({top / max(1, churn):.1%})</b> in this selection. Test an outreach pilot before estimating savings.</div>'
    )


def analytics():
    header(
        "Analytics",
        "Segment explorer",
        "Compare rates and volumes before choosing a group to investigate.",
    )
    data = dataset()
    options = {
        "Contract": "Contract",
        "Payment method": "PaymentMethod",
        "Internet service": "InternetService",
        "Tenure": "tenure_band",
        "Tech support": "TechSupport",
        "Billing": "PaperlessBilling",
    }
    a, b = st.columns(2)
    field = options[a.selectbox("Group customers by", list(options), index=1)]
    plan = b.selectbox("Contract filter", ["All plans", *sorted(data.Contract.unique())])
    if plan != "All plans":
        data = data[data.Contract == plan]
    table = (
        data.groupby(field)
        .agg(
            Accounts=("churned", "size"),
            Churned=("churned", "sum"),
            Rate=("churned", "mean"),
            Average_bill=("MonthlyCharges", "mean"),
        )
        .reset_index()
    )
    chart = (
        alt.Chart(table)
        .mark_bar(color="#097565", cornerRadiusEnd=5, size=26)
        .encode(
            y=alt.Y(field + ":N", sort="-x", title=None),
            x=alt.X("Rate:Q", axis=alt.Axis(format="%"), title="Observed churn share"),
            tooltip=[field, "Accounts", "Churned", alt.Tooltip("Rate:Q", format=".2%")],
        )
    )
    st.altair_chart(chart.properties(height=225), width="stretch")
    st.dataframe(
        table.style.format({"Rate": "{:.2%}", "Average_bill": "${:.2f}"}),
        hide_index=True,
        width="stretch",
    )
    st.download_button("Download segments", table.to_csv(index=False), "segments.csv")
    with st.expander("Explore accounts"):
        query = st.text_input("Find a customer ID")
        st.dataframe(
            data[data.customerID.str.contains(query, case=False, regex=False)].drop(
                columns="snapshot_id"
            ),
            hide_index=True,
        )
    with st.expander("Research · Behavioral clusters and association tests"):
        st.caption(
            "Full IBM sample. Four groups were identified from monthly bills and tenure. Associations are exploratory."
        )
        st.dataframe(pd.read_csv(STUDY / "clusters.csv"), hide_index=True)
        st.dataframe(
            pd.read_csv(PROJECT_ROOT / "reports/analytics/associations.csv"), hide_index=True
        )


def campaign():
    st.subheader("Campaign scenarios")
    st.caption(
        "Illustrative 90-day contribution margin. Adjust the assumed outreach effect independently of model scores."
    )
    a, b, c = st.columns(3)
    budget = a.number_input("Budget ($)", 0, 1000000, 1500)
    cost = b.number_input("Cost per contact ($)", 1, 1000, 5)
    limit = c.number_input("Eligible accounts", 0, 100000, 500)
    uplift = a.slider("Incremental retention (pp)", 0, 30, 6)
    margin = b.number_input("Margin per retained account ($)", 1, 10000, 120)
    capacity_limit = c.number_input("Review capacity", 0, 100000, 100)
    r = scenario(budget, cost, limit, uplift / 100, margin, capacity_limit)
    metrics(
        [
            ("Net value", f"${r['net']:,.0f}", "Scenario estimate"),
            ("Contacts", f"{r['contacts']:,}", f"${r['spend']:,.0f} spend"),
            ("Extra retained", f"{r['retained']:.1f}", "Expected accounts"),
            ("Break-even", f"{cost / margin:.1%}", "Incremental retention"),
        ]
    )
    st.caption(
        f"Scenario ROI {r['net'] / r['spend']:.1%}"
        if r["spend"]
        else "ROI unavailable with zero spend."
    )
    cases = pd.DataFrame(
        [
            {
                "Effect (pp)": i,
                "Net margin ($)": scenario(budget, cost, limit, i / 100, margin, capacity_limit)[
                    "net"
                ],
            }
            for i in range(31)
        ]
    )
    st.line_chart(cases, x="Effect (pp)", y="Net margin ($)", color="#0b7367", height=210)
    st.download_button("Download scenarios", cases.to_csv(index=False), "campaign.csv")


def research():
    header(
        "Model lab",
        "Ranking and calibration",
        "Research challenger on a reserved sample of 1,409 accounts.",
        "Study · Separate from API",
    )
    info = json.loads((STUDY / "evaluation.json").read_text())
    k = st.select_slider("Accounts available for review", [25, 50, 100, 200, 400], 100)
    row = pd.read_csv(STUDY / "capacity.csv").set_index("reviews").loc[k]
    metrics(
        [
            ("Churners found", f"{int(row.hits)} / {k}", "Observed labels"),
            ("Lift", f"{row.lift:.2f}×", "Against random review"),
            ("Recall", f"{row.recall:.1%}", "Of 374 churners"),
            ("Simple rule", f"{k * info['rule_precision']:.1f}", "Expected churners"),
        ]
    )
    st.caption(
        "Simple rule samples monthly contracts with ≤12 months of tenure. Unweighted logistic regression achieved 0.855 ROC-AUC. No campaign outcomes are included."
    )
    a, b = st.columns(2)
    a.subheader("Calibration")
    cal = pd.read_csv(STUDY / "calibration.csv")
    line = (
        alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]}))
        .mark_line(strokeDash=[5, 4], color="#92a09b")
        .encode(x="x", y="y")
    )
    points = (
        alt.Chart(cal)
        .mark_line(point=True, color="#067668")
        .encode(
            x=alt.X("score:Q", title="Mean score"),
            y=alt.Y("rate:Q", title="Observed share"),
            tooltip=["score", "rate", "customers"],
        )
    )
    a.altair_chart((points + line).properties(height=260), width="stretch")
    b.subheader("Global SHAP")
    impacts = pd.read_csv(STUDY / "global_shap.csv").head(7)
    b.altair_chart(
        alt.Chart(impacts)
        .mark_bar(color="#0d786b")
        .encode(
            y=alt.Y("feature:N", sort="-x", title=None),
            x=alt.X("mean_absolute_contribution:Q", title="Mean absolute contribution"),
            tooltip=list(impacts.columns),
        )
        .properties(height=260),
        width="stretch",
    )
    st.warning(
        "At the study cutoff, false positives affected 56.6% of senior non-churners and 26.2% of other non-churners. Review contact rules before use."
    )
    for name in ["validation", "subgroups", "ablation", "thresholds", "capacity"]:
        with st.expander(name.title()):
            table = pd.read_csv(STUDY / f"{name}.csv")
            st.dataframe(table, hide_index=True)
            st.download_button(f"Export {name}", table.to_csv(index=False), f"{name}.csv")
