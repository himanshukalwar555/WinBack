"""Checks that churn snapshots never use future data and label churn correctly."""
import pandas as pd

from prepare_data import clean, snapshot


def make_transactions():
    rows = [
        # invoice, customer, date, quantity, price
        ("1001", 1, "2010-01-10", 2, 10.0),    # A: before cutoff
        ("1002", 1, "2010-07-05", 50, 100.0),  # A: after cutoff (must not leak)
        ("1003", 2, "2010-05-01", 1, 20.0),    # B: before cutoff, never returns
        ("C1004", 2, "2010-05-02", -1, 20.0),  # B: a cancellation
        ("1005", 3, "2009-10-01", 1, 5.0),     # C: inactive > 180 days
    ]
    df = pd.DataFrame(rows, columns=["Invoice", "Customer ID", "InvoiceDate", "Quantity", "Price"])
    df["StockCode"] = "X1"
    df["Description"] = "item"
    df["Country"] = "UK"
    return clean(df)


def test_features_use_only_the_past():
    snap = snapshot(make_transactions(), "2010-06-01").set_index("Customer ID")
    a = snap.loc[1]
    assert a["orders"] == 1
    assert a["spend"] == 20.0            # the £5,000 order after the cutoff is ignored


def test_churn_labels():
    snap = snapshot(make_transactions(), "2010-06-01").set_index("Customer ID")
    assert snap.loc[1, "churned"] == 0   # bought again within 90 days
    assert snap.loc[2, "churned"] == 1   # never came back


def test_inactive_customers_are_excluded():
    snap = snapshot(make_transactions(), "2010-06-01")
    assert 3 not in snap["Customer ID"].values


def test_cancellations_are_counted_not_treated_as_sales():
    snap = snapshot(make_transactions(), "2010-06-01").set_index("Customer ID")
    assert snap.loc[2, "cancellations"] == 1
    assert snap.loc[2, "orders"] == 1


def test_splits_do_not_overlap_in_time():
    from prepare_data import CUTOFFS, HORIZON
    last_train_label_end = pd.Timestamp(CUTOFFS["train"][-1]) + HORIZON
    last_valid_label_end = pd.Timestamp(CUTOFFS["valid"][-1]) + HORIZON
    assert last_train_label_end <= pd.Timestamp(CUTOFFS["valid"][0])
    assert last_valid_label_end <= pd.Timestamp(CUTOFFS["test"][0])
