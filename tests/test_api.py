"""Checks the API's endpoints (runs on the CSV, no database needed)."""
import os

os.environ.pop("DATABASE_URL", None)

from fastapi.testclient import TestClient  # noqa: E402

from api import app  # noqa: E402

client = TestClient(app)
CUSTOMER = dict(orders=4, spend=850.0, products=25, recency_days=75, tenure_days=300,
                orders_90d=1, spend_90d=120.0, cancellations=0, month=6)


def test_home_redirects_to_docs():
    r = client.get("/", follow_redirects=False)
    assert r.status_code in (302, 307)
    assert r.headers["location"] == "/docs"


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_predict():
    r = client.post("/predict", json=CUSTOMER)
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"churn_probability", "value_90d", "expected_saving", "top_reasons"}


def test_predict_rejects_bad_input():
    assert client.post("/predict", json={**CUSTOMER, "orders": 0}).status_code == 422
    assert client.post("/predict", json={**CUSTOMER, "month": 13}).status_code == 422


def test_customers_sorted_by_expected_saving():
    rows = client.get("/customers?limit=10").json()
    assert 0 < len(rows) <= 10
    savings = [r["expected_saving"] for r in rows]
    assert savings == sorted(savings, reverse=True)
    assert all(r["target"] for r in rows)
