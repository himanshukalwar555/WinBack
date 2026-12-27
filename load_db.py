"""Day 5B: upload scored customers to the Neon PostgreSQL database.

Usage (PowerShell), with your Neon connection string:
    $env:DATABASE_URL = "postgresql://..."
    python load_db.py
"""
import os
import sys

import pandas as pd
from sqlalchemy import create_engine, text


def engine_from_env():
    url = os.getenv("DATABASE_URL")
    if not url:
        sys.exit("DATABASE_URL is not set. See the instructions at the top of this file.")
    # SQLAlchemy needs to be told to use the psycopg (version 3) driver
    url = url.replace("postgresql://", "postgresql+psycopg://", 1)
    url = url.replace("postgres://", "postgresql+psycopg://", 1)
    return create_engine(url)


def main():
    df = pd.read_csv("scored_customers.csv")
    for c in ["reason_1", "reason_2", "reason_3"]:
        df[c] = df[c].fillna("")
    df["Customer ID"] = df["Customer ID"].astype(int)
    eng = engine_from_env()
    df.to_sql("scored_customers", eng, if_exists="replace", index=False)
    with eng.connect() as conn:
        n = conn.execute(text("SELECT COUNT(*) FROM scored_customers")).scalar()
        t = conn.execute(text("SELECT COUNT(*) FROM scored_customers WHERE target")).scalar()
    print(f"Uploaded {n} customers ({t} recommended to contact) to the database.")


if __name__ == "__main__":
    main()
