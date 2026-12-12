"""Bronze layer ETL: ingest raw LendingClub CSV and build a stratified 5,000-row sample."""

import argparse
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from etl.spark_session import build_spark_session, wait_for_spark_ui

RAW_DATA_PATH = Path("data/accepted_2007_to_2018Q4.csv.gz")
BRONZE_OUTPUT_DIR = Path("data/bronze/loans_raw")
SAMPLING_SEED = 42

# Exact deterministic sample counts per loan_status (total = 5,000 accounts)
STRATA_TARGETS: dict[str, int] = {
    "Default": 40,
    "Late (31-120 days)": 1200,
    "Late (16-30 days)": 1000,
    "In Grace Period": 1000,
    "Charged Off": 1000,
    "Current": 760,
}

BRONZE_COLUMNS: list[str] = [
    "id",
    "loan_amnt",
    "funded_amnt",
    "term",
    "int_rate",
    "installment",
    "grade",
    "sub_grade",
    "emp_title",
    "emp_length",
    "home_ownership",
    "annual_inc",
    "verification_status",
    "issue_d",
    "loan_status",
    "pymnt_plan",
    "purpose",
    "title",
    "addr_state",
    "dti",
    "delinq_2yrs",
    "fico_range_low",
    "fico_range_high",
    "inq_last_6mths",
    "mths_since_last_delinq",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "out_prncp",
    "total_pymnt",
    "total_rec_prncp",
    "total_rec_int",
    "total_rec_late_fee",
    "recoveries",
    "last_pymnt_d",
    "last_pymnt_amnt",
    "next_pymnt_d",
    "last_credit_pull_d",
    "last_fico_range_high",
    "last_fico_range_low",
    "collections_12_mths_ex_med",
    "acc_now_delinq",
    "tot_coll_amt",
    "tot_cur_bal",
    "delinq_amnt",
    "pub_rec_bankruptcies",
    "hardship_flag",
    "hardship_status",
    "debt_settlement_flag",
    "settlement_status",
    "settlement_amount",
]


def _target_count_expr() -> F.Column:
    """Build a Spark CASE expression mapping each loan_status to its target sample size."""
    expr = F.lit(0)
    for status, target in STRATA_TARGETS.items():
        expr = F.when(F.col("loan_status") == status, F.lit(target)).otherwise(expr)
    return expr


def extract_bronze(
    spark: SparkSession,
    input_path: Path = RAW_DATA_PATH,
    seed: int = SAMPLING_SEED,
) -> DataFrame:
    """Read raw LendingClub CSV as strings and draw an exact stratified 5,000-row sample."""
    raw_df = (
        spark.read.option("header", "true")
        .option("inferSchema", "false")
        .option("multiLine", "true")
        .option("escape", '"')
        .csv(str(input_path))
        .select(*BRONZE_COLUMNS)
    )

    # Filter out embedded quarterly summary footer lines and non-target statuses
    valid_df = raw_df.filter(
        F.col("id").rlike("^[0-9]+$")
        & F.col("loan_status").isin(list(STRATA_TARGETS.keys()))
    )

    # Deterministic per-stratum ordering via xxhash64 avoids driver collect()
    stratum_window = Window.partitionBy("loan_status").orderBy(
        F.xxhash64(F.col("id"), F.lit(seed))
    )

    sampled_df = (
        valid_df.withColumn("_row_num", F.row_number().over(stratum_window))
        .filter(F.col("_row_num") <= _target_count_expr())
        .drop("_row_num")
        .withColumn("_ingested_at", F.current_timestamp())
        .withColumn("_source_file", F.lit(input_path.as_posix()))
    )
    return sampled_df


def run_bronze(
    input_path: Path = RAW_DATA_PATH,
    output_dir: Path = BRONZE_OUTPUT_DIR,
    keep_ui: bool = False,
) -> None:
    """Execute the Bronze ETL stage and write the raw CSV snapshot."""
    if not input_path.exists():
        raise FileNotFoundError(f"Raw dataset not found at: {input_path}")

    spark = build_spark_session("lendingclub-bronze-etl")
    try:
        bronze_df = extract_bronze(spark, input_path=input_path)
        bronze_df.coalesce(1).write.mode("overwrite").option("header", "true").csv(
            str(output_dir)
        )

        # Read back from written Bronze output to verify persisted counts
        written_df = (
            spark.read.option("header", "true")
            .option("inferSchema", "false")
            .csv(str(output_dir))
        )
        total_rows = written_df.count()
        print(f"Bronze layer written to {output_dir} ({total_rows} rows)")
        written_df.groupBy("loan_status").count().orderBy(F.desc("count")).show(
            truncate=False
        )
        wait_for_spark_ui(spark, keep_ui=keep_ui)
    finally:
        spark.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Bronze ETL stage.")
    parser.add_argument(
        "--keep-ui",
        action="store_true",
        help="Keep Spark Web UI alive after completion until Enter is pressed.",
    )
    args = parser.parse_args()
    run_bronze(keep_ui=args.keep_ui)
