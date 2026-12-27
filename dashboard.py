"""Day 5: retention dashboard.

Run locally:  streamlit run dashboard.py
"""
import os

import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="Churn and Retention Dashboard", layout="wide")
try:                                         # Streamlit Cloud secrets, then env var
    API_URL = st.secrets.get("API_URL", "") or os.getenv("API_URL", "")
except Exception:
    API_URL = os.getenv("API_URL", "")


@st.cache_data
def load(version):                       # reloads whenever the file changes
    df = pd.read_csv("scored_customers.csv")
    for c in ["reason_1", "reason_2", "reason_3"]:
        df[c] = df[c].fillna("")
    df["risk_pct"] = (df["churn_probability"] * 100).round()
    return df


def draft_email(customer_id, row):
    if API_URL:
        r = requests.post(f"{API_URL}/winback-email/{customer_id}", timeout=90)
        if r.status_code != 200:
            raise RuntimeError(r.json().get("detail", f"Error {r.status_code}"))
        return r.json()
    from winback import generate_email
    return generate_email(row)


def predict(payload):
    if API_URL:
        r = requests.post(f"{API_URL}/predict", json=payload, timeout=90)
        r.raise_for_status()
        return r.json()
    from scoring import score
    return score(payload)


df = load(os.path.getmtime("scored_customers.csv"))
targets = df[df["target"]]
estimated = targets["expected_saving"].sum() - 5 * len(targets)
realised = (targets["churned"] * 0.20 * targets["value_90d"] - 5).sum()

st.title("Customer Churn and Retention Dashboard")
st.caption("Online Retail II test period (snapshot 1 Sep 2011). Churn = no purchase in the "
           "next 90 days. Savings assume a £5 offer that keeps 20% of would-be churners.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Customers scored", f"{len(df):,}")
c2.metric("High risk (over 50%)", f"{(df['churn_probability'] > 0.5).sum():,}")
c3.metric("Recommended to contact", f"{len(targets):,}")
c4.metric("Back-tested net saving", f"£{realised:,.0f}",
          help="What contacting these customers would have earned, checked against what "
               "they actually did. The model's own estimate beforehand was "
               f"£{estimated:,.0f}.")

tab1, tab2, tab3 = st.tabs(["Who to contact", "Score a customer", "Insights"])

with tab1:
    st.subheader("Customers to contact, ranked by expected saving")
    cols = ["Customer ID", "risk_pct", "value_90d", "expected_saving",
            "reason_1", "reason_2", "reason_3", "orders", "recency_days"]
    st.dataframe(
        targets[cols].rename(columns={
            "risk_pct": "Churn risk", "value_90d": "Value per 90 days (£)",
            "expected_saving": "Expected saving (£)", "reason_1": "Top reason",
            "reason_2": "2nd reason", "reason_3": "3rd reason", "orders": "Past orders",
            "recency_days": "Days since last order"}),
        hide_index=True, width="stretch",
        column_config={
            "Churn risk": st.column_config.ProgressColumn(
                "Churn risk", min_value=0, max_value=100, format="%d%%"),
            "Value per 90 days (£)": st.column_config.NumberColumn(format="£%.0f"),
            "Expected saving (£)": st.column_config.NumberColumn(format="£%.0f")})
    st.download_button("Download contact list (CSV)",
                       targets[cols].drop(columns="risk_pct").assign(
                           churn_probability=targets["churn_probability"]).to_csv(index=False),
                       "contact_list.csv")

    st.subheader("Draft a win-back email with AI")
    st.caption("Gemini writes a short email based on the customer's churn signals. "
               "Always review it before sending.")
    pick = st.selectbox("Customer", targets["Customer ID"].astype(int).head(50).tolist())
    if st.button("Draft email"):
        row = targets[targets["Customer ID"].astype(int) == pick].iloc[0].to_dict()
        with st.spinner("Writing (the API may take up to a minute to wake up)..."):
            try:
                email = draft_email(pick, row)
                for issue in email.get("needs_review", []):
                    st.warning(f"Check before sending: the draft may mention {issue}.")
                st.text_input("Subject", email["subject"])
                st.text_area("Email", email["body"], height=220)
            except Exception as e:
                st.warning(str(e))

with tab2:
    st.subheader("Predict churn for one customer")
    with st.form("score"):
        a, b, c = st.columns(3)
        payload = {
            "orders": a.number_input("Past orders", 1, 1000, 4),
            "spend": a.number_input("Total spend (£)", 0.0, 1e7, 850.0),
            "products": a.number_input("Distinct products", 1, 5000, 25),
            "recency_days": b.number_input("Days since last order", 0, 800, 75),
            "tenure_days": b.number_input("Days since first order", 0, 800, 300),
            "cancellations": b.number_input("Cancelled orders", 0, 500, 0),
            "orders_90d": c.number_input("Orders in last 90 days", 0, 500, 1),
            "spend_90d": c.number_input("Spend in last 90 days (£)", 0.0, 1e7, 120.0),
            "month": c.selectbox("Month", range(1, 13), index=5),
        }
        go = st.form_submit_button("Predict")
    if go:
        with st.spinner("Scoring (the API may take up to a minute to wake up)..."):
            try:
                res = predict(payload)
                x, y, z = st.columns(3)
                x.metric("Churn risk", f"{res['churn_probability']:.0%}")
                y.metric("Value per 90 days", f"£{res['value_90d']:,.0f}")
                z.metric("Expected saving if contacted", f"£{res['expected_saving']:,.2f}")
                st.caption("Scored by the live prediction API" if API_URL
                           else "Scored locally (no API address set)")
                if res["top_reasons"]:
                    st.write("**Main reasons for the risk:** " + ", ".join(res["top_reasons"]))
                st.write("**Recommendation:** " + ("contact this customer"
                         if res["expected_saving"] > 5 else "not worth a £5 offer"))
            except Exception as e:
                st.error(f"Could not get a prediction: {e}")

with tab3:
    st.subheader("What the analysis found")
    figs = [("targeting_value", "Value of each targeting strategy"),
            ("budget_sensitivity", "Value by campaign size"),
            ("profit_sensitivity", "Profit under different assumptions"),
            ("calibration", "Probability calibration"),
            ("feature_importance", "What drives predictions"),
            ("cohort_retention", "Cohort retention"),
            ("churn_by_orders", "Churn by order history"),
            ("churn_by_recency", "Churn by recency"),
            ("churn_by_snapshot", "Seasonality")]
    left, right = st.columns(2)
    for i, (name, caption) in enumerate(figs):
        path = f"figures/{name}.png"
        if os.path.exists(path):
            (left if i % 2 == 0 else right).image(path, caption=caption)
