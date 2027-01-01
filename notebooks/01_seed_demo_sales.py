# Databricks notebook source
# MAGIC %md
# MAGIC # 01 — Seed workspace.sales (deterministic)
# MAGIC SPEC §7: customers, orders (~5K over 8 quarters), targets. Seeded RNG so on-screen
# MAGIC numbers reproduce between recording takes. Generated locally, no external download
# MAGIC (SPEC §9 trial network limit).

"""Deterministic seeder for workspace.sales (SPEC §7).

build_rows(seed) is pure Python and runs anywhere (tests included). write_tables() needs
a Spark session and only runs inside Databricks.
"""
import datetime as dt
import random

SEED = 20261222
REGIONS = ("EMEA", "AMER", "APAC")
SEGMENTS = ("Enterprise", "Mid-Market", "SMB")
QUARTERS = ("2025-Q1", "2025-Q2", "2025-Q3", "2025-Q4",
            "2026-Q1", "2026-Q2", "2026-Q3", "2026-Q4")
CUSTOMERS_PER_REGION = 20
ORDERS_TARGET = 5000


def _quarter_bounds(quarter: str):
    year, q = int(quarter[:4]), int(quarter[-1])
    start_month = 3 * (q - 1) + 1
    start = dt.date(year, start_month, 1)
    end_month = start_month + 3
    end = dt.date(year + (end_month > 12), (end_month - 1) % 12 + 1, 1)
    return start, end - dt.timedelta(days=1)


def build_rows(seed: int = SEED):
    """Return (customers, orders, targets) as lists of dicts. Same seed -> same output."""
    rng = random.Random(seed)

    customers = []
    cid = 1
    for region in REGIONS:
        for i in range(CUSTOMERS_PER_REGION):
            customers.append({
                "customer_id": cid,
                "name": f"{region}-Account-{i + 1:03d}",
                "region": region,
                "segment": rng.choice(SEGMENTS),
                # ~1 in 20 accounts are internal test accounts (excluded by instructions)
                "is_test": rng.random() < 0.05,
            })
            cid += 1

    orders = []
    per_quarter = ORDERS_TARGET // len(QUARTERS)
    oid = 1
    for quarter in QUARTERS:
        start, end = _quarter_bounds(quarter)
        span = (end - start).days
        for _ in range(per_quarter):
            cust = rng.choice(customers)
            orders.append({
                "order_id": oid,
                "customer_id": cust["customer_id"],
                "order_date": start + dt.timedelta(days=rng.randint(0, span)),
                "gross_amount": round(rng.uniform(200.0, 20000.0), 2),
                "status": "cancelled" if rng.random() < 0.08 else "completed",
            })
            oid += 1

    targets = []
    for region in REGIONS:
        for quarter in QUARTERS:
            targets.append({
                "region": region,
                "quarter": quarter,
                "target_amount": round(rng.uniform(4_000_000, 6_000_000), 2),
            })

    return customers, orders, targets


DDL = {
    "customers": """CREATE OR REPLACE TABLE workspace.sales.customers (
        customer_id BIGINT, name STRING, region STRING, segment STRING, is_test BOOLEAN)""",
    "orders": """CREATE OR REPLACE TABLE workspace.sales.orders (
        order_id BIGINT, customer_id BIGINT, order_date DATE,
        gross_amount DECIMAL(12,2), status STRING)""",
    "targets": """CREATE OR REPLACE TABLE workspace.sales.targets (
        region STRING, quarter STRING, target_amount DECIMAL(12,2))""",
}


def write_tables(spark):
    """Databricks-only: write the three Delta tables. Requires a Spark session."""
    customers, orders, targets = build_rows()
    spark.sql("CREATE SCHEMA IF NOT EXISTS workspace.sales")
    for name, rows in (("customers", customers), ("orders", orders), ("targets", targets)):
        spark.sql(DDL[name])
        spark.createDataFrame(rows).write.mode("append").saveAsTable(f"workspace.sales.{name}")
    return {"customers": len(customers), "orders": len(orders), "targets": len(targets)}


if __name__ == "__main__" and "spark" in globals():
    print(write_tables(globals()["spark"]))
