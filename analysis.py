"""Day 2: cohort, retention and churn analysis.

Usage: python analysis.py online_retail_II.xlsx
Needs: pip install pandas openpyxl matplotlib
Run prepare_data.py first (this reads train.csv).
Charts go to the figures/ folder. Key numbers print at the end.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import pandas as pd

from prepare_data import clean, load

BLUE = "#257de0"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#eef5fe", "#9dc8f7", "#519ced", "#2370cd", "#0e3d7e"])

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": AXIS,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "figure.dpi": 150, "savefig.bbox": "tight",
})


def get_clean(path):
    """Load the Excel file once, then reuse a fast cached copy."""
    if os.path.exists("clean.pkl"):
        return pd.read_pickle("clean.pkl")
    df = clean(load(path))
    df.to_pickle("clean.pkl")
    return df


def finish(ax, title, subtitle, name):
    ax.set_title(f"{title}\n", loc="left", fontsize=12, fontweight="bold")
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, color=INK2, fontsize=9)
    plt.savefig(f"figures/{name}.png")
    plt.close()


def cohort_retention(buys):
    """% of each first-purchase-month cohort that buys again k months later."""
    b = buys[["Customer ID", "InvoiceDate"]].copy()
    b["month"] = b["InvoiceDate"].dt.to_period("M")
    b["cohort"] = b.groupby("Customer ID")["month"].transform("min")
    # Dec 2009 is when the data starts, so that "cohort" mixes in older customers.
    b = b[(b["cohort"] >= pd.Period("2010-01", "M")) & (b["cohort"] <= pd.Period("2010-12", "M"))]
    b["k"] = (b["month"] - b["cohort"]).apply(lambda x: x.n)
    b = b[b["k"] <= 12]
    counts = b.groupby(["cohort", "k"])["Customer ID"].nunique().unstack(fill_value=0)
    table = counts.div(counts[0], axis=0) * 100

    fig, ax = plt.subplots(figsize=(9, 5))
    shown = table.drop(columns=0)
    im = ax.imshow(shown.values, cmap=BLUES, aspect="auto", vmin=0)
    ax.set_xticks(range(len(shown.columns)), shown.columns)
    ax.set_yticks(range(len(shown.index)),
                  [f"{p.strftime('%b %Y')} (n={counts.loc[p, 0]})" for p in shown.index])
    ax.set_xlabel("Months after first purchase")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("% of cohort buying that month")
    cb.outline.set_visible(False)
    finish(ax, "Only about 1 in 5 new customers buys again the next month",
           "Share of each 2010 cohort that bought again, by month", "cohort_retention")
    return table


def monthly_trend(buys):
    m = buys.set_index("InvoiceDate").resample("MS").agg(
        {"Customer ID": "nunique", "amount": "sum"})
    m = m[m.index < "2011-12-01"]          # Dec 2011 is a partial month
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True)
    for ax, col, label in [(axes[0], "Customer ID", "Active customers"),
                           (axes[1], "amount", "Revenue (£ thousands)")]:
        y = m[col] / (1000 if col == "amount" else 1)
        ax.plot(m.index, y, color=BLUE, linewidth=2)
        ax.set_ylabel(label)
        ax.set_ylim(bottom=0)
    axes[0].set_title("Activity climbs each autumn before Christmas\n",
                      loc="left", fontsize=12, fontweight="bold")
    axes[0].text(0, 1.04, "Monthly active customers and revenue, Dec 2009 to Nov 2011",
                 transform=axes[0].transAxes, color=INK2, fontsize=9)
    plt.savefig("figures/monthly_trend.png")
    plt.close()


def bar_chart(series, title, subtitle, xlabel, name):
    fig, ax = plt.subplots(figsize=(8, 4))
    x = range(len(series))
    ax.bar(x, series.values * 100, color=BLUE, width=0.6)
    ax.set_xticks(x, series.index)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Churn rate (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="x", visible=False)
    for i, v in enumerate(series.values):
        ax.text(i, v * 100 + 2, f"{v:.0%}", ha="center", color=INK, fontsize=9)
    finish(ax, title, subtitle, name)


def main(path):
    os.makedirs("figures", exist_ok=True)
    df = get_clean(path)
    buys = df[~df["cancelled"]]
    train = pd.read_csv("train.csv")

    table = cohort_retention(buys)
    monthly_trend(buys)

    rec = pd.cut(train["recency_days"], [-1, 30, 60, 90, 120, 180],
                 labels=["0-30", "31-60", "61-90", "91-120", "121-180"])
    by_rec = train.groupby(rec, observed=True)["churned"].mean()
    bar_chart(by_rec, "Churn nearly doubles as the last order gets older",
              "Churn rate by days since last purchase (training snapshots)",
              "Days since last purchase", "churn_by_recency")

    freq = pd.cut(train["orders"], [0, 1, 2, 5, 10, 10**6],
                  labels=["1", "2", "3-5", "6-10", "11+"])
    by_freq = train.groupby(freq, observed=True)["churned"].mean()
    bar_chart(by_freq, "Repeat buyers rarely churn",
              "Churn rate by number of past orders (training snapshots)",
              "Past orders", "churn_by_orders")

    all_snaps = pd.concat([pd.read_csv(f"{s}.csv") for s in ["train", "valid", "test"]])
    by_cut = all_snaps.groupby("cutoff")["churned"].mean()
    by_cut.index = pd.to_datetime(by_cut.index).strftime("%b %Y")
    bar_chart(by_cut, "Churn falls when the next 90 days cover the autumn rush",
              "Churn rate by snapshot date (all splits)", "Snapshot date", "churn_by_snapshot")

    spend = buys.groupby("Customer ID")["amount"].sum().sort_values(ascending=False)
    top20 = spend.head(int(len(spend) * 0.2)).sum() / spend.sum()
    one_time = (buys.groupby("Customer ID")["Invoice"].nunique() == 1).mean()

    print("KEY FINDINGS")
    print(f"- Avg month-1 retention of 2010 cohorts: {table[1].mean():.1f}%")
    print(f"- Customers who only ever ordered once: {one_time:.1%}")
    print(f"- Revenue share from top 20% of customers: {top20:.1%}")
    print(f"- Churn, last order 0-30 days ago: {by_rec.iloc[0]:.1%}; "
          f"121-180 days ago: {by_rec.iloc[-1]:.1%}")
    print(f"- Churn, 1 past order: {by_freq.iloc[0]:.1%}; 11+ orders: {by_freq.iloc[-1]:.1%}")
    print("- Churn by snapshot: " + ", ".join(f"{k} {v:.0%}" for k, v in by_cut.items()))
    print("Charts saved in the figures folder.")


if __name__ == "__main__":
    main(sys.argv[1])
