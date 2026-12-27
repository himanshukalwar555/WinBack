"""Shared scoring logic used by the API and the dashboard."""
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

SUCCESS_RATE = 0.20
NAMES = {
    "orders": "Number of past orders", "spend": "Total spend",
    "products": "Distinct products bought", "recency_days": "Days since last order",
    "tenure_days": "Days since first order", "avg_order_value": "Average order value",
    "orders_90d": "Orders in last 90 days", "spend_90d": "Spend in last 90 days",
    "cancellations": "Cancelled orders", "q_mar": "Season: March snapshot",
    "q_jun": "Season: June snapshot", "q_sep": "Season: September snapshot",
    "q_dec": "Season: December snapshot",
}
# Map any calendar month to the nearest snapshot month the model was trained on
NEAREST_SNAPSHOT = {1: 12, 2: 3, 3: 3, 4: 3, 5: 6, 6: 6, 7: 6, 8: 9, 9: 9, 10: 9, 11: 12, 12: 12}

_models = joblib.load("models.joblib")
MODEL, FEATURES = _models["xgb"], _models["features"]
CALIBRATOR = _models.get("calibrator")   # isotonic, fitted on validation data


def score(c: dict) -> dict:
    """c holds orders, spend, products, recency_days, tenure_days,
    orders_90d, spend_90d, cancellations and month (1-12)."""
    row = {k: float(c[k]) for k in ["orders", "spend", "products", "recency_days",
                                     "tenure_days", "orders_90d", "spend_90d", "cancellations"]}
    row["avg_order_value"] = row["spend"] / max(row["orders"], 1)
    snap = NEAREST_SNAPSHOT[int(c["month"])]
    for col, m in zip(["q_mar", "q_jun", "q_sep", "q_dec"], [3, 6, 9, 12]):
        row[col] = int(snap == m)
    X = pd.DataFrame([row])[FEATURES]

    p = float(MODEL.predict_proba(X)[0, 1])
    if CALIBRATOR is not None:
        p = float(CALIBRATOR.predict([p])[0])
    value = row["spend"] / max(row["tenure_days"], 90) * 90
    contribs = MODEL.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[0, :-1]
    customer = [j for j, f in enumerate(FEATURES) if not f.startswith("q_")]  # skip season
    order = sorted(customer, key=lambda j: -contribs[j])[:3]
    reasons = [NAMES[FEATURES[j]] for j in order if contribs[j] > 0]
    return {"churn_probability": round(p, 3),
            "value_90d": round(value, 2),
            "expected_saving": round(p * SUCCESS_RATE * value, 2),
            "top_reasons": reasons}
