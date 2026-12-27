"""Day 3: train and compare churn models, tracked in MLflow.

Usage: python train.py
Needs: pip install scikit-learn xgboost mlflow joblib
Reads train.csv and valid.csv. Leaves test.csv untouched until Day 4.
"""
import itertools
import os

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from xgboost import XGBClassifier

BASE = ["orders", "spend", "products", "recency_days", "tenure_days",
        "avg_order_value", "orders_90d", "spend_90d", "cancellations"]
SEASON = ["q_mar", "q_jun", "q_sep", "q_dec"]   # month of the snapshot
FEATURES = BASE + SEASON


def load(split):
    df = pd.read_csv(f"{split}.csv", parse_dates=["cutoff"])
    for col, month in zip(SEASON, [3, 6, 9, 12]):
        df[col] = (df["cutoff"].dt.month == month).astype(int)
    return df[FEATURES], df["churned"]


def predict_churn(models, X):
    """Calibrated churn probability if a calibrator exists, else raw XGBoost."""
    p = models["xgb"].predict_proba(X)[:, 1]
    cal = models.get("calibrator")
    return cal.predict(p) if cal is not None else p


def scores(y, p):
    return {"pr_auc": average_precision_score(y, p),
            "roc_auc": roc_auc_score(y, p),
            "brier": brier_score_loss(y, p)}


def log_run(name, params, metrics):
    with mlflow.start_run(run_name=name):
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)


def main():
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("churn")
    X_tr, y_tr = load("train")
    X_va, y_va = load("valid")
    results = {}

    # 0. Simple rule: the older the last order, the higher the risk
    p = X_va["recency_days"] / X_va["recency_days"].max()
    results["Recency rule"] = scores(y_va, p)
    log_run("recency_rule", {"model": "rule"}, results["Recency rule"])

    # 1. Logistic regression baseline (log-scaled features)
    lr = make_pipeline(FunctionTransformer(np.log1p), StandardScaler(),
                       LogisticRegression(max_iter=1000))
    lr.fit(X_tr, y_tr)
    results["Logistic regression"] = scores(y_va, lr.predict_proba(X_va)[:, 1])
    log_run("logistic_regression", {"model": "logreg"}, results["Logistic regression"])

    # 2. XGBoost: small grid, picked on validation PR-AUC
    best, best_model, best_params = None, None, None
    for depth, lr_rate, child in itertools.product([2, 3, 4], [0.03, 0.1], [1, 10]):
        params = {"max_depth": depth, "learning_rate": lr_rate, "min_child_weight": child,
                  "n_estimators": 2000, "subsample": 0.8, "colsample_bytree": 0.8,
                  "early_stopping_rounds": 50, "eval_metric": "aucpr"}
        m = XGBClassifier(**params, random_state=42, n_jobs=-1)
        m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        s = scores(y_va, m.predict_proba(X_va)[:, 1])
        log_run(f"xgb_d{depth}_lr{lr_rate}_c{child}",
                {**params, "model": "xgboost", "best_iteration": m.best_iteration}, s)
        if best is None or s["pr_auc"] > best["pr_auc"]:
            best, best_model, best_params = s, m, params
    results["XGBoost (best)"] = best

    print(f"Validation results (churn rate {y_va.mean():.1%}, so a random guess scores "
          f"PR-AUC about {y_va.mean():.3f})")
    print(f"{'Model':<22}{'PR-AUC':>8}{'ROC-AUC':>9}{'Brier':>8}")
    for name, s in results.items():
        print(f"{name:<22}{s['pr_auc']:>8.3f}{s['roc_auc']:>9.3f}{s['brier']:>8.3f}")
    print(f"Best XGBoost: depth {best_params['max_depth']}, learning rate "
          f"{best_params['learning_rate']}, min_child_weight {best_params['min_child_weight']}, "
          f"{best_model.best_iteration + 1} trees")

    joblib.dump({"logreg": lr, "xgb": best_model, "features": FEATURES}, "models.joblib")
    print("Saved models.joblib. See all runs with:  mlflow ui --backend-store-uri sqlite:///mlflow.db")


if __name__ == "__main__":
    main()
