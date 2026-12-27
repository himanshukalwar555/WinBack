"""Day 1: clean Online Retail II and build churn snapshots.

Usage: python prepare_data.py online_retail_II.xlsx
Needs: pip install pandas openpyxl
"""
import sys
import pandas as pd

HORIZON = pd.Timedelta(days=90)    # churn = no purchase in the next 90 days
ACTIVE = pd.Timedelta(days=180)    # only score customers who bought recently
CUTOFFS = {
    "train": ["2010-06-01", "2010-09-01", "2010-12-01", "2011-03-01"],
    "valid": ["2011-06-01"],
    "test": ["2011-09-01"],
}


def load(path):
    if path.endswith(".csv"):
        return pd.read_csv(path, dtype={"Invoice": str, "StockCode": str})
    sheets = pd.read_excel(path, sheet_name=None, dtype={"Invoice": str, "StockCode": str})
    return pd.concat(sheets.values(), ignore_index=True)


def clean(df):
    df = df.drop_duplicates().dropna(subset=["Customer ID"]).copy()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["cancelled"] = df["Invoice"].str.startswith("C")
    sale = ~df["cancelled"] & (df["Quantity"] > 0) & (df["Price"] > 0)
    df = df[sale | df["cancelled"]].copy()
    df["amount"] = df["Quantity"] * df["Price"]
    return df


def snapshot(df, cutoff):
    cutoff = pd.Timestamp(cutoff)
    past = df[df["InvoiceDate"] < cutoff]          # features: past only
    buys = past[~past["cancelled"]]
    f = buys.groupby("Customer ID").agg(
        first=("InvoiceDate", "min"),
        last=("InvoiceDate", "max"),
        orders=("Invoice", "nunique"),
        spend=("amount", "sum"),
        products=("StockCode", "nunique"),
    )
    f = f[f["last"] >= cutoff - ACTIVE]
    f["recency_days"] = (cutoff - f["last"]).dt.days
    f["tenure_days"] = (cutoff - f["first"]).dt.days
    f["avg_order_value"] = f["spend"] / f["orders"]
    recent = buys[buys["InvoiceDate"] >= cutoff - HORIZON]
    f["orders_90d"] = recent.groupby("Customer ID")["Invoice"].nunique()
    f["spend_90d"] = recent.groupby("Customer ID")["amount"].sum()
    f["cancellations"] = past[past["cancelled"]].groupby("Customer ID")["Invoice"].nunique()
    f = f.fillna({"orders_90d": 0, "spend_90d": 0, "cancellations": 0})

    future = df[(df["InvoiceDate"] >= cutoff) & (df["InvoiceDate"] < cutoff + HORIZON)
                & ~df["cancelled"]]
    f["churned"] = (~f.index.isin(future["Customer ID"])).astype(int)
    f["cutoff"] = cutoff
    return f.drop(columns=["first", "last"]).reset_index()


def main(path):
    df = clean(load(path))
    for split, cutoffs in CUTOFFS.items():
        out = pd.concat([snapshot(df, c) for c in cutoffs], ignore_index=True)
        out.to_csv(f"{split}.csv", index=False)
        print(f"{split}: {len(out)} rows, churn rate {out['churned'].mean():.1%}")


if __name__ == "__main__":
    main(sys.argv[1])
