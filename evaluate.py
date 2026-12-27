"""Day 4: final test results, explanations and cost-based targeting.

Usage: python evaluate.py
Run train.py first. This is the first and only time test.csv is used.
Outputs: figures/feature_importance.png, figures/targeting_value.png,
         scored_customers.csv (used by the dashboard on Day 5)
"""
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb

from train import load, predict_churn, scores
from analysis import BLUE, INK, INK2, finish   # same chart style as Day 2

# ---- Business assumptions (state these in your README) ----
OFFER_COST = 5.0       # £ cost of one retention offer (discount, email, call)
SUCCESS_RATE = 0.20    # share of would-be churners the offer actually keeps
BUDGET_SHARE = 0.20    # we can afford to contact only this share of customers
# Value saved = the customer's average spend per 90 days so far.

NAMES = {
    "orders": "Number of past orders", "spend": "Total spend",
    "products": "Distinct products bought", "recency_days": "Days since last order",
    "tenure_days": "Days since first order", "avg_order_value": "Average order value",
    "orders_90d": "Orders in last 90 days", "spend_90d": "Spend in last 90 days",
    "cancellations": "Cancelled orders", "q_mar": "Season: March snapshot",
    "q_jun": "Season: June snapshot", "q_sep": "Season: September snapshot",
    "q_dec": "Season: December snapshot",
}


def value_90d(X):
    return X["spend"] / np.maximum(X["tenure_days"], 90) * 90


def expected_saving(p, X):
    """Expected £ kept by contacting a customer, before the offer cost."""
    return p * SUCCESS_RATE * value_90d(X)


def top_k(score, k):
    mask = pd.Series(False, index=score.index)
    mask[score.sort_values(ascending=False).index[:k]] = True
    return mask


def realised_value(mask, X, y):
    """Net £ a campaign would have made, judged with the true outcomes."""
    return (y * SUCCESS_RATE * value_90d(X) - OFFER_COST)[mask].sum()


def main():
    os.makedirs("figures", exist_ok=True)
    m = joblib.load("models.joblib")
    X, y = load("test")

    # 1. Final, honest test scores
    p_raw = m["xgb"].predict_proba(X)[:, 1]
    p_xgb = predict_churn(m, X)          # calibrated, used for all decisions below
    p_lr = m["logreg"].predict_proba(X)[:, 1]
    p_rule = X["recency_days"] / X["recency_days"].max()
    print(f"TEST RESULTS (churn rate {y.mean():.1%})")
    print(f"{'Model':<22}{'PR-AUC':>8}{'ROC-AUC':>9}{'Brier':>8}")
    rows = [("Recency rule", p_rule), ("Logistic regression", p_lr), ("XGBoost", p_raw)]
    if "calibrator" in m:
        rows.append(("XGBoost (calibrated)", p_xgb))
    for name, p in rows:
        s = scores(y, p)
        print(f"{name:<22}{s['pr_auc']:>8.3f}{s['roc_auc']:>9.3f}{s['brier']:>8.3f}")

    # 2. SHAP values (XGBoost's built-in TreeSHAP); last column is the base value
    contribs = m["xgb"].get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[:, :-1]
    imp = pd.Series(np.abs(contribs).mean(axis=0), index=X.columns).sort_values()
    imp = imp[imp > 0]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh([NAMES[c] for c in imp.index], imp.values, color=BLUE, height=0.6)
    ax.set_xlabel("Average impact on churn prediction (mean |SHAP|, log-odds)")
    ax.grid(axis="y", visible=False)
    finish(ax, f"Biggest driver of churn predictions: {NAMES[imp.index[-1]]}",
           "Feature importance from SHAP values, test set", "feature_importance")

    # 3. Who to target with a fixed budget (true labels only score each strategy)
    n = len(X)
    k = int(n * BUDGET_SHARE)
    rng = np.random.default_rng(0)
    p_xgb_s = pd.Series(p_xgb, index=X.index)
    candidates = {
        "Random customers": pd.Series(rng.random(n), index=X.index),
        "Highest spenders": value_90d(X),
        "Recency rule": p_rule,
        "Model: highest churn risk": p_xgb_s,
        "Model: highest expected saving": expected_saving(p_xgb_s, X),
    }
    strategies = {name: realised_value(top_k(sc, k), X, y) for name, sc in candidates.items()}
    churners_found = {name: int(y[top_k(sc, k)].sum()) for name, sc in candidates.items()}
    fig, ax = plt.subplots(figsize=(8, 4.2))
    names, vals = list(strategies), list(strategies.values())
    ax.barh(names, vals, color=BLUE, height=0.6)
    ax.axvline(0, color=INK2, linewidth=0.8)
    ax.set_xlabel("Estimated net value of the campaign (£)")
    ax.grid(axis="y", visible=False)
    for i, v in enumerate(vals):
        label = f"£{v:,.0f}" if v >= 0 else f"-£{-v:,.0f}"
        ax.text(v, i, f"  {label}  ", va="center", color=INK, fontsize=9,
                ha="left" if v >= 0 else "right")
    lo, hi = min(vals + [0]), max(vals + [0])
    pad = (hi - lo) * 0.18 or 1
    ax.set_xlim(lo - (pad if lo < 0 else 0), hi + pad)
    finish(ax, f"Estimated value of contacting the top {BUDGET_SHARE:.0%} of customers",
           f"{k} customers each; assumes £{OFFER_COST:.0f} per offer and {SUCCESS_RATE:.0%} "
           "of churners saved, test set",
           "targeting_value")

    print(f"\nTARGETING: contact {k} of {n} customers ({BUDGET_SHARE:.0%}), "
          f"£{OFFER_COST:.0f} per offer, {SUCCESS_RATE:.0%} of churners saved")
    print(f"{'Strategy':<32}{'Churners reached':>17}{'Net value':>12}")
    for name, v in strategies.items():
        print(f"{name:<32}{churners_found[name]:>17}{'£' + format(v, ',.0f'):>12}")

    # 4. Scored customers with top 3 reasons, for the dashboard
    raw = pd.read_csv("test.csv")
    out = raw[["Customer ID", "orders", "spend", "recency_days", "churned"]].copy()
    out["churn_probability"] = p_xgb.round(3)
    out["value_90d"] = value_90d(X).round(2)
    out["expected_saving"] = expected_saving(p_xgb_s, X).round(2)
    out["target"] = top_k(expected_saving(p_xgb_s, X), k).values
    # Season explains timing, not a customer's own behaviour, so leave it out of reasons
    ranked = contribs.copy()
    ranked[:, [X.columns.get_loc(c) for c in X.columns if c.startswith("q_")]] = -np.inf
    top = np.argsort(-ranked, axis=1)[:, :3]
    for i in range(3):
        out[f"reason_{i + 1}"] = [NAMES[X.columns[j]] if ranked[r, j] > 0 else ""
                                  for r, j in enumerate(top[:, i])]
    out.sort_values("expected_saving", ascending=False).to_csv("scored_customers.csv", index=False)
    print("\nSaved scored_customers.csv and 2 charts in figures.")


if __name__ == "__main__":
    main()
