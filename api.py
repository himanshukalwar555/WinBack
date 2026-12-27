"""Day 5: prediction API.

Run locally:  uvicorn api:app --reload
Then open http://127.0.0.1:8000/docs to try it.
"""
import os

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from scoring import score
from winback import EmailError, generate_email

app = FastAPI(title="Churn Prediction API", version="1.0")
DATABASE_URL = os.getenv("DATABASE_URL")   # set on Day 5B; CSV is used until then
_engine = None


class Customer(BaseModel):
    orders: int = Field(ge=1, examples=[4])
    spend: float = Field(ge=0, examples=[850.0])
    products: int = Field(ge=1, examples=[25])
    recency_days: int = Field(ge=0, examples=[75])
    tenure_days: int = Field(ge=0, examples=[300])
    orders_90d: int = Field(ge=0, examples=[1])
    spend_90d: float = Field(ge=0, examples=[120.0])
    cancellations: int = Field(ge=0, examples=[0])
    month: int = Field(ge=1, le=12, examples=[6], description="Month of the prediction")


def load_customers() -> pd.DataFrame:
    global _engine
    if DATABASE_URL:
        if _engine is None:
            from load_db import engine_from_env
            _engine = engine_from_env()
        return pd.read_sql("SELECT * FROM scored_customers", _engine)
    return pd.read_csv("scored_customers.csv")


@app.get("/", include_in_schema=False)
def home():
    return RedirectResponse("/docs")


@app.get("/health")
def health():
    return {"status": "ok", "data_source": "database" if DATABASE_URL else "csv"}


@app.post("/predict")
def predict(c: Customer):
    return score(c.model_dump())


@app.get("/customers")
def customers(limit: int = Query(20, ge=1, le=500), target_only: bool = True):
    df = load_customers()
    if target_only:
        df = df[df["target"].astype(bool)]
    df = df.sort_values("expected_saving", ascending=False).head(limit)
    return df.fillna("").to_dict(orient="records")


@app.post("/winback-email/{customer_id}")
def winback_email(customer_id: int):
    """Draft a personal win-back email for one customer, using Gemini."""
    df = load_customers()
    row = df[df["Customer ID"].astype(int) == customer_id]
    if row.empty:
        raise HTTPException(404, "Customer not found")
    try:
        return generate_email(row.iloc[0].fillna("").to_dict())
    except EmailError as e:
        raise HTTPException(503, str(e))
