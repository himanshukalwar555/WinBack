"""Day 7: is the result robust? Bootstrap, budget sensitivity, profitability, calibration.

Usage: python robustness.py
Run evaluate.py first. Uses the trained models; nothing is retrained on test data.
Outputs: 3 charts in figures/ and a summary printed at the end.
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss

from analysis import INK, INK2, finish
from evaluate import OFFER_COST, SUCCESS_RATE, top_k, value_90d
from train import load, predict_churn

# Categorical colours in fixed order (validated palette), one per strategy
COLORS = {"Model: highest expected saving": "#257de0", "Highest spenders": "#f47230",
          "Recency rule": "#00b894", "Model: highest churn risk": "#6a4ce2",
          "Random customers": "#8a8a8a"}
N_BOOT = 1000


def strategy_scores(X, p, seed=0):
    rng = np.random.default_rng(seed)
    v = value_90d(X)
    p = pd.Series(p, index=X.index)
    return {"Model: highest expected saving": p * v,
            "Highest spenders": v,
            "Recency rule": X["recency_days"].astype(float),
            "Model: highest churn risk": p,
            "Random customers": pd.Series(rng.random(len(X)), index=X.index)}


def net_value(score, X, y, share, cost=OFFER_COST, success=SUCCESS_RATE):
    k = int(len(X) * share)
    mask = top_k(score, k)
    return (y * success * value_90d(X) - cost)[mask].sum()


def bootstrap(X, y, p):
    """Resample customers with replacement; compare model with highest spenders."""
    rng = np.random.default_rng(42)
    v = value_90d(X).to_numpy()
    yv = y.to_numpy()
    ev = p * v
    n, k = len(X), int(len(X) * 0.20)
    diffs, upl = [], []
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        gain = yv[i] * SUCCESS_RATE * v[i] - OFFER_COST
        m = gain[np.argsort(-ev[i], kind="stable")[:k]].sum()
        s = gain[np.argsort(-v[i], kind="stable")[:k]].sum()
        diffs.append(m - s)
        upl.append((m - s) / abs(s) if s else np.nan)
    return np.array(diffs), np.array(upl)


def budget_chart(X, y, scores):
    shares = [0.05, 0.10, 0.20, 0.30, 0.50]
    res = pd.DataFrame({name: [net_value(sc, X, y, s) for s in shares]
                        for name, sc in scores.items()}, index=shares)
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    for name in res.columns:
        ax.plot(res.index * 100, res[name] / 1000, color=COLORS[name], linewidth=2,
                marker="o", markersize=8, markeredgecolor="white", markeredgewidth=2,
                label=name)
    ax.set_xlabel("Share of customers contacted (%)")
    ax.set_ylabel("Net value (£ thousands)")
    ax.set_xticks([s * 100 for s in shares])
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", ncol=3,
              bbox_to_anchor=(0.5, -0.16))
    finish(ax, "Net value by campaign size, for each targeting strategy",
           f"Test set; £{OFFER_COST:.0f} per offer, {SUCCESS_RATE:.0%} of churners saved",
           "budget_sensitivity")
    return res


def profit_heatmap(X, y, score):
    costs = [1, 2, 5, 10, 20]
    rates = [0.05, 0.10, 0.20, 0.30, 0.40]
    grid = np.array([[net_value(score, X, y, 0.20, c, r) for c in costs] for r in rates])
    lim = np.abs(grid).max()
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list(
        "div", ["#c0392b", "#f18a59", "#efefef", "#519ced", "#1757ac"])
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.imshow(grid, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(len(costs)), [f"£{c}" for c in costs])
    ax.set_yticks(range(len(rates)), [f"{r:.0%}" for r in rates])
    ax.set_xlabel("Cost per offer")
    ax.set_ylabel("Share of churners an offer keeps")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(len(rates)):
        for j in range(len(costs)):
            val = grid[i, j]
            ax.text(j, i, f"£{val / 1000:,.1f}k" if val >= 0 else f"-£{-val / 1000:,.1f}k",
                    ha="center", va="center", fontsize=9,
                    color="white" if abs(val) > lim * 0.55 else INK)
    finish(ax, "Campaign profit under different assumptions",
           "Net value of contacting the top 20% by expected saving, test set",
           "profit_sensitivity")
    return grid, costs, rates


def calibration(models, X_va, y_va, X_te, y_te):
    p_xgb_va = models["xgb"].predict_proba(X_va)[:, 1]
    p_xgb = models["xgb"].predict_proba(X_te)[:, 1]
    p_lr = models["logreg"].predict_proba(X_te)[:, 1]
    iso = models.get("calibrator") or IsotonicRegression(out_of_bounds="clip").fit(
        p_xgb_va, y_va)                   # always fitted on validation, never on test
    p_iso = iso.predict(p_xgb)

    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.plot([0, 1], [0, 1], color=INK2, linewidth=1, linestyle="--")
    ax.text(0.62, 0.55, "perfect calibration", color=INK2, fontsize=8, rotation=42)
    for name, p, col in [("XGBoost", p_xgb, "#257de0"),
                         ("Logistic regression", p_lr, "#f47230"),
                         ("XGBoost + isotonic", p_iso, "#00b894")]:
        frac, mean = calibration_curve(y_te, p, n_bins=10, strategy="quantile")
        ax.plot(mean, frac, color=col, linewidth=2, marker="o", markersize=8,
                markeredgecolor="white", markeredgewidth=2, label=name)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Predicted churn probability")
    ax.set_ylabel("Actual churn rate")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    finish(ax, "Do predicted probabilities match reality?",
           "Calibration on the test set, 10 equal-size groups", "calibration")

    def ece(p):
        bins = pd.qcut(p, 10, duplicates="drop")
        d = pd.DataFrame({"p": p, "y": y_te.to_numpy(), "b": bins})
        g = d.groupby("b", observed=True).agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
        return (np.abs(g["p"] - g["y"]) * g["n"]).sum() / g["n"].sum()

    return {name: (brier_score_loss(y_te, p), ece(p))
            for name, p in [("XGBoost", p_xgb), ("Logistic regression", p_lr),
                            ("XGBoost + isotonic", p_iso)]}


def main():
    models = joblib.load("models.joblib")
    X_va, y_va = load("valid")
    X, y = load("test")
    p = predict_churn(models, X)          # calibrated if calibrate.py has been run
    scores = strategy_scores(X, p)

    diffs, upl = bootstrap(X, y, p)
    res = budget_chart(X, y, scores)
    grid, costs, rates = profit_heatmap(X, y, scores["Model: highest expected saving"])
    cal = calibration(models, X_va, y_va, X, y)

    lo, hi = np.percentile(diffs, [2.5, 97.5])
    ulo, uhi = np.nanpercentile(upl, [2.5, 97.5])
    print(f"1. BOOTSTRAP ({N_BOOT} resamples, top 20%): model minus highest spenders")
    print(f"   Average gain £{diffs.mean():,.0f}  (95% CI £{lo:,.0f} to £{hi:,.0f})")
    print(f"   Uplift {np.nanmean(upl):.1%}  (95% CI {ulo:.1%} to {uhi:.1%})")
    print(f"   Model beats highest spenders in {(diffs > 0).mean():.1%} of resamples")

    print("\n2. NET VALUE BY CAMPAIGN SIZE (£)")
    print(res.rename(index=lambda s: f"{s:.0%}").round(0).astype(int).to_string())
    print("   Winner at each size: " + ", ".join(
        f"{s:.0%} {res.loc[s].idxmax().split(':')[-1].strip()}" for s in res.index))

    print("\n3. PROFIT SENSITIVITY (top 20% by expected saving)")
    print(f"   Profitable in {(grid > 0).sum()} of {grid.size} cost/success combinations")
    print(f"   Lowest £{grid.min():,.0f}, highest £{grid.max():,.0f}")
    print("   Note: with a fixed budget every strategy pays the same total offer cost, so")
    print("   cost and success rate change how much is earned, not which strategy wins.")

    print("\n4. CALIBRATION (test set; lower is better)")
    for name, (b, e) in cal.items():
        print(f"   {name:<22} Brier {b:.3f}   calibration error {e:.3f}")
    print("\nSaved 3 charts in figures: budget_sensitivity, profit_sensitivity, calibration.")


if __name__ == "__main__":
    main()
