"""Checks the scoring logic shared by the API and dashboard."""
import pytest

from scoring import NAMES, NEAREST_SNAPSHOT, score

CUSTOMER = dict(orders=4, spend=850.0, products=25, recency_days=75, tenure_days=300,
                orders_90d=1, spend_90d=120.0, cancellations=0, month=6)


def test_score_returns_valid_probability():
    r = score(CUSTOMER)
    assert 0.0 <= r["churn_probability"] <= 1.0
    assert r["expected_saving"] == pytest.approx(
        r["churn_probability"] * 0.20 * r["value_90d"], abs=0.01)


def test_reasons_never_mention_season():
    for month in range(1, 13):
        reasons = score({**CUSTOMER, "month": month})["top_reasons"]
        assert len(reasons) <= 3
        assert all(not r.startswith("Season") for r in reasons)
        assert all(r in NAMES.values() for r in reasons)


def test_every_month_maps_to_a_trained_snapshot():
    assert set(NEAREST_SNAPSHOT) == set(range(1, 13))
    assert set(NEAREST_SNAPSHOT.values()) <= {3, 6, 9, 12}


def test_long_inactive_customer_is_riskier_than_active_one():
    active = score({**CUSTOMER, "recency_days": 5, "orders_90d": 3, "spend_90d": 400.0})
    gone = score({**CUSTOMER, "recency_days": 170, "orders_90d": 0, "spend_90d": 0.0})
    assert gone["churn_probability"] >= active["churn_probability"]
