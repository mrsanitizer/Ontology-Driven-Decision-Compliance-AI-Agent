"""Gold layer ETL: compute delinquency cohorts, Propensity-to-Pay, Parquet tables, and MongoDB telemetry."""

import argparse
import os
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pymongo import ASCENDING, MongoClient, ReplaceOne
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, IntegerType

from etl.spark_session import build_spark_session, wait_for_spark_ui

SILVER_INPUT_DIR = Path("data/silver/loans_clean")
GOLD_METRICS_DIR = Path("data/gold/borrower_metrics")
GOLD_COHORTS_DIR = Path("data/gold/cohort_summary")

DEFAULT_MONGO_URI = "mongodb://127.0.0.1:27017"
DEFAULT_MONGO_DB = "collections_compliance"
SEED_REFERENCE_DATE = datetime(2026, 12, 10, 12, 0, 0, tzinfo=timezone.utc)
HASH_SEED = 42

GOLD_METRIC_COLUMNS: list[str] = [
    "loan_id",
    "loan_amnt",
    "loan_balance",
    "term_months",
    "int_rate",
    "installment",
    "annual_inc",
    "dti_ratio",
    "fico_score",
    "last_fico_score",
    "delinq_2yrs",
    "mths_since_last_delinq",
    "loan_status",
    "grade",
    "sub_grade",
    "purpose",
    "addr_state",
    "home_ownership",
    "has_hardship",
    "has_debt_settlement",
    "has_payment_plan",
    "days_past_due",
    "delinquency_cohort",
    "propensity_to_pay",
    "risk_tier",
    "settlement_eligible",
    "_gold_processed_at",
]


def _clamp(col: F.Column, low: float, high: float) -> F.Column:
    """Clamp a numeric Spark column between low and high bounds."""
    return F.greatest(F.lit(low), F.least(F.lit(high), col))


def transform_gold(silver_df: DataFrame) -> tuple[DataFrame, DataFrame]:
    """Derive delinquency cohorts, days_past_due, Propensity-to-Pay, and cohort aggregates."""
    dpd_hash = F.abs(F.xxhash64(F.col("loan_id"), F.lit(HASH_SEED)))

    days_past_due_col = (
        F.when(F.col("loan_status") == "Current", F.lit(0))
        .when(F.col("loan_status") == "In Grace Period", F.lit(1) + F.pmod(dpd_hash, F.lit(15)))
        .when(F.col("loan_status") == "Late (16-30 days)", F.lit(16) + F.pmod(dpd_hash, F.lit(15)))
        .when(F.col("loan_status") == "Late (31-120 days)", F.lit(31) + F.pmod(dpd_hash, F.lit(90)))
        .otherwise(F.lit(121) + F.pmod(dpd_hash, F.lit(60)))
        .cast(IntegerType())
    )

    df = silver_df.withColumn("days_past_due", days_past_due_col)

    cohort_col = (
        F.when(F.col("days_past_due") == 0, F.lit("CURRENT"))
        .when(F.col("days_past_due") <= 30, F.lit("EARLY_STAGE"))
        .when(F.col("days_past_due") <= 90, F.lit("MID_STAGE"))
        .when(F.col("days_past_due") <= 120, F.lit("LATE_STAGE"))
        .otherwise(F.lit("CHARGE_OFF_OR_DEFAULT"))
    )

    # Fallback to origination FICO when last_fico_score uses LendingClub's <300 sentinel
    effective_fico = F.when(
        F.col("last_fico_score") >= 300.0, F.col("last_fico_score")
    ).otherwise(F.col("fico_score"))

    fico_norm = _clamp((effective_fico - F.lit(500.0)) / F.lit(350.0), 0.0, 1.0)
    dti_norm = _clamp(F.col("dti_ratio") / F.lit(45.0), 0.0, 1.0)
    dpd_norm = _clamp(F.col("days_past_due") / F.lit(180.0), 0.0, 1.0)
    delinq_norm = _clamp(F.col("delinq_2yrs") / F.lit(5.0), 0.0, 1.0)

    raw_propensity = (
        F.lit(0.45) * fico_norm
        + F.lit(0.25) * (F.lit(1.0) - dpd_norm)
        + F.lit(0.20) * (F.lit(1.0) - dti_norm)
        + F.lit(0.10) * (F.lit(1.0) - delinq_norm)
    )
    propensity_col = F.round(_clamp(raw_propensity, 0.05, 0.95), 4).cast(DoubleType())

    df = (
        df.withColumn("delinquency_cohort", cohort_col)
        .withColumn("propensity_to_pay", propensity_col)
        .withColumn(
            "risk_tier",
            F.when(F.col("days_past_due") == 0, F.lit("LOW"))
            .when(
                (F.col("days_past_due") <= 30) & (F.col("propensity_to_pay") >= 0.50),
                F.lit("MEDIUM"),
            )
            .when(
                (F.col("days_past_due") <= 90) & (F.col("propensity_to_pay") >= 0.40),
                F.lit("HIGH"),
            )
            .otherwise(F.lit("CRITICAL")),
        )
        .withColumn(
            "settlement_eligible",
            (F.col("days_past_due") >= 90) & (F.col("loan_balance") >= 1000.0),
        )
        .withColumn("_gold_processed_at", F.current_timestamp())
    )

    metrics_df = df.select(*GOLD_METRIC_COLUMNS)

    cohorts_df = (
        metrics_df.groupBy("delinquency_cohort", "risk_tier")
        .agg(
            F.count("*").alias("account_count"),
            F.round(F.sum("loan_balance"), 2).alias("total_balance"),
            F.round(F.avg("loan_balance"), 2).alias("avg_loan_balance"),
            F.round(F.avg("dti_ratio"), 2).alias("avg_dti_ratio"),
            F.round(F.avg("days_past_due"), 1).alias("avg_days_past_due"),
            F.round(F.avg("propensity_to_pay"), 4).alias("avg_propensity_to_pay"),
            F.sum(F.when(F.col("settlement_eligible"), 1).otherwise(0)).alias(
                "settlement_eligible_count"
            ),
        )
        .orderBy("delinquency_cohort", "risk_tier")
    )

    return metrics_df, cohorts_df


def _build_operational_doc(row: dict[str, Any]) -> dict[str, Any]:
    """Deterministically generate semi-structured servicing & dispute telemetry per loan_id."""
    loan_id = str(row["loan_id"])
    rng = random.Random(int(loan_id))

    cohort = row["delinquency_cohort"]
    dpd = int(row["days_past_due"])
    has_hardship = bool(row["has_hardship"])
    has_settlement = bool(row["has_debt_settlement"])
    balance = float(row["loan_balance"])

    if cohort == "CURRENT":
        calls_last_7d = rng.choices([0, 1, 2], weights=[0.75, 0.20, 0.05])[0]
        dispute_status = rng.choices(
            ["NONE", "PENDING_VERIFICATION", "ACTIVE_LEGAL"],
            weights=[0.96, 0.03, 0.01],
        )[0]
    elif cohort == "EARLY_STAGE":
        calls_last_7d = rng.choices([0, 1, 2, 3, 4], weights=[0.15, 0.30, 0.30, 0.15, 0.10])[0]
        dispute_status = rng.choices(
            ["NONE", "PENDING_VERIFICATION", "ACTIVE_LEGAL"],
            weights=[0.86, 0.10, 0.04],
        )[0]
    else:
        calls_last_7d = rng.choices([1, 2, 3, 4, 5], weights=[0.10, 0.25, 0.30, 0.20, 0.15])[0]
        dispute_status = rng.choices(
            ["NONE", "PENDING_VERIFICATION", "ACTIVE_LEGAL"],
            weights=[0.76, 0.13, 0.11],
        )[0]

    preferred_channel = rng.choices(["VOICE", "SMS", "EMAIL"], weights=[0.40, 0.38, 0.22])[0]
    has_active_dispute = dispute_status != "NONE"

    notes: list[dict[str, str]] = []
    base_ts = SEED_REFERENCE_DATE - timedelta(days=rng.randint(1, 6))

    if dispute_status == "ACTIVE_LEGAL":
        notes.append(
            {
                "timestamp": (base_ts - timedelta(days=1)).isoformat(),
                "channel": "LEGAL_NOTICE",
                "author": "compliance_desk",
                "note": "Borrower attorney submitted formal representation and debt dispute notice; cease automated outreach.",
            }
        )
    elif dispute_status == "PENDING_VERIFICATION":
        notes.append(
            {
                "timestamp": (base_ts - timedelta(days=2)).isoformat(),
                "channel": preferred_channel,
                "author": "servicing_rep",
                "note": "Borrower contested late fee calculation; balance validation packet queued.",
            }
        )

    if has_hardship:
        notes.append(
            {
                "timestamp": (base_ts - timedelta(days=3)).isoformat(),
                "channel": "EMAIL",
                "author": "hardship_team",
                "note": "Hardship indicator active on account; evaluate temporary payment relief options.",
            }
        )
    elif has_settlement:
        notes.append(
            {
                "timestamp": (base_ts - timedelta(days=2)).isoformat(),
                "channel": "VOICE",
                "author": "recovery_desk",
                "note": f"Prior debt settlement inquiry noted on ${balance:,.2f} remaining balance.",
            }
        )

    if calls_last_7d >= 3:
        notes.append(
            {
                "timestamp": base_ts.isoformat(),
                "channel": "VOICE",
                "author": "dialer_telemetry",
                "note": f"Reached {calls_last_7d} outbound voice attempts in past 7 days; check frequency cap before voice dial.",
            }
        )
    elif dpd == 0:
        notes.append(
            {
                "timestamp": base_ts.isoformat(),
                "channel": "EMAIL",
                "author": "servicing_system",
                "note": "Account current with no delinquency flags; routine statement cycle.",
            }
        )
    else:
        notes.append(
            {
                "timestamp": base_ts.isoformat(),
                "channel": preferred_channel,
                "author": "servicing_rep",
                "note": f"Account {dpd} days past due (${balance:,.2f} balance); awaiting payment commitment.",
            }
        )

    return {
        "loan_id": loan_id,
        "calls_last_7d": calls_last_7d,
        "preferred_channel": preferred_channel,
        "has_active_dispute": has_active_dispute,
        "dispute_status": dispute_status,
        "recent_notes": notes,
        "seeded_at": SEED_REFERENCE_DATE.isoformat(),
    }


def seed_mongodb(metrics_df: DataFrame, mongo_uri: str, mongo_db_name: str) -> dict[str, int]:
    """Upsert deterministic operational documents into MongoDB and initialize audit indexes."""
    rows = [
        r.asDict()
        for r in metrics_df.select(
            "loan_id",
            "delinquency_cohort",
            "days_past_due",
            "has_hardship",
            "has_debt_settlement",
            "loan_balance",
        ).collect()
    ]
    ops_docs = [_build_operational_doc(r) for r in rows]

    client = MongoClient(mongo_uri, serverSelectionTimeoutMS=5000)
    try:
        client.admin.command("ping")
        db = client[mongo_db_name]

        ops_col = db["borrower_ops"]
        ops_col.create_index([("loan_id", ASCENDING)], unique=True)
        ops_col.create_index([("dispute_status", ASCENDING)])
        ops_col.create_index([("calls_last_7d", ASCENDING)])

        requests = [
            ReplaceOne({"loan_id": doc["loan_id"]}, doc, upsert=True)
            for doc in ops_docs
        ]
        if requests:
            ops_col.bulk_write(requests, ordered=False)

        audit_col = db["decision_audit_log"]
        audit_col.create_index([("loan_id", ASCENDING)])
        audit_col.create_index([("created_at", ASCENDING)])
        audit_col.create_index([("guardrail_triggered", ASCENDING)])
        audit_col.create_index([("escalated_to_human", ASCENDING)])

        return {
            "total_ops_docs": ops_col.count_documents({}),
            "active_disputes": ops_col.count_documents({"has_active_dispute": True}),
            "active_legal": ops_col.count_documents({"dispute_status": "ACTIVE_LEGAL"}),
            "voice_cap_reached": ops_col.count_documents({"calls_last_7d": {"$gte": 3}}),
        }
    finally:
        client.close()


def run_gold(
    input_dir: Path = SILVER_INPUT_DIR,
    metrics_dir: Path = GOLD_METRICS_DIR,
    cohorts_dir: Path = GOLD_COHORTS_DIR,
    keep_ui: bool = False,
) -> None:
    """Execute the Gold ETL stage: write Gold Parquet tables and seed MongoDB."""
    load_dotenv()
    if not input_dir.exists():
        raise FileNotFoundError(
            f"Silver input not found at {input_dir}. Run `uv run python -m etl.silver` first."
        )

    mongo_uri = os.getenv("MONGO_URI", DEFAULT_MONGO_URI)
    mongo_db = os.getenv("MONGO_DB", DEFAULT_MONGO_DB)

    spark = build_spark_session("lendingclub-gold-etl")
    try:
        silver_df = spark.read.parquet(str(input_dir))
        metrics_df, cohorts_df = transform_gold(silver_df)

        metrics_df.coalesce(1).write.mode("overwrite").parquet(str(metrics_dir))
        cohorts_df.coalesce(1).write.mode("overwrite").parquet(str(cohorts_dir))

        written_metrics = spark.read.parquet(str(metrics_dir))
        written_cohorts = spark.read.parquet(str(cohorts_dir))

        print(f"Gold borrower_metrics written to {metrics_dir} ({written_metrics.count()} rows)")
        print(f"Gold cohort_summary written to {cohorts_dir} ({written_cohorts.count()} rows)")
        written_cohorts.show(truncate=False)

        mongo_stats = seed_mongodb(written_metrics, mongo_uri=mongo_uri, mongo_db_name=mongo_db)
        print(f"MongoDB ({mongo_db}.borrower_ops) seeded: {mongo_stats}")

        wait_for_spark_ui(spark, keep_ui=keep_ui)
    finally:
        spark.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Gold ETL stage and MongoDB seed.")
    parser.add_argument(
        "--keep-ui",
        action="store_true",
        help="Keep Spark Web UI alive after completion until Enter is pressed.",
    )
    args = parser.parse_args()
    run_gold(keep_ui=args.keep_ui)
