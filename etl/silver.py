"""Silver layer ETL: clean, deduplicate, type-cast, and impute nulls into Parquet."""

import argparse
from pathlib import Path

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, IntegerType

from etl.spark_session import build_spark_session, wait_for_spark_ui

BRONZE_INPUT_DIR = Path("data/bronze/loans_raw")
SILVER_OUTPUT_DIR = Path("data/silver/loans_clean")

DOUBLE_COLUMNS: list[str] = [
    "loan_amnt",
    "funded_amnt",
    "int_rate",
    "installment",
    "annual_inc",
    "dti",
    "revol_bal",
    "revol_util",
    "out_prncp",
    "total_pymnt",
    "total_rec_prncp",
    "total_rec_int",
    "total_rec_late_fee",
    "recoveries",
    "last_pymnt_amnt",
    "tot_coll_amt",
    "tot_cur_bal",
    "delinq_amnt",
    "settlement_amount",
]

INT_COLUMNS: list[str] = [
    "delinq_2yrs",
    "fico_range_low",
    "fico_range_high",
    "inq_last_6mths",
    "mths_since_last_delinq",
    "open_acc",
    "pub_rec",
    "total_acc",
    "last_fico_range_high",
    "last_fico_range_low",
    "collections_12_mths_ex_med",
    "acc_now_delinq",
    "pub_rec_bankruptcies",
]

BOOL_FLAG_RENAMES: dict[str, str] = {
    "hardship_flag": "has_hardship",
    "debt_settlement_flag": "has_debt_settlement",
    "pymnt_plan": "has_payment_plan",
}

IMPUTE_DEFAULTS: dict[str, int | float] = {
    "dti": 0.0,
    "revol_util": 0.0,
    "mths_since_last_delinq": 999,
    "delinq_2yrs": 0,
    "pub_rec": 0,
    "pub_rec_bankruptcies": 0,
    "collections_12_mths_ex_med": 0,
    "acc_now_delinq": 0,
    "tot_coll_amt": 0.0,
    "tot_cur_bal": 0.0,
    "delinq_amnt": 0.0,
    "recoveries": 0.0,
    "total_rec_late_fee": 0.0,
    "total_rec_prncp": 0.0,
    "out_prncp": 0.0,
    "settlement_amount": 0.0,
    "last_pymnt_amnt": 0.0,
    "inq_last_6mths": 0,
    "emp_length_years": 0,
}

CRITICAL_NON_NULL_COLS: list[str] = [
    "loan_id",
    "loan_amnt",
    "loan_balance",
    "dti_ratio",
    "loan_status",
    "fico_score",
]


def transform_silver(bronze_df: DataFrame) -> DataFrame:
    """Clean, deduplicate, type-cast, and standardize Bronze loan records."""
    df = (
        bronze_df.withColumn("loan_id", F.trim(F.col("id")))
        .drop("id")
        .filter(
            F.col("loan_id").isNotNull()
            & (F.col("loan_id") != "")
            & F.col("loan_status").isNotNull()
            & F.col("loan_amnt").isNotNull()
        )
        .dropDuplicates(["loan_id"])
    )

    for col_name in DOUBLE_COLUMNS:
        cleaned = F.nullif(F.trim(F.col(col_name)), F.lit(""))
        df = df.withColumn(col_name, cleaned.cast(DoubleType()))

    for col_name in INT_COLUMNS:
        cleaned = F.nullif(F.trim(F.col(col_name)), F.lit(""))
        # LendingClub CSV encodes integer counts as float strings like '0.0' or '675.0'
        df = df.withColumn(col_name, cleaned.cast(DoubleType()).cast(IntegerType()))

    for raw_flag, bool_col in BOOL_FLAG_RENAMES.items():
        df = df.withColumn(
            bool_col,
            F.coalesce(F.upper(F.trim(F.col(raw_flag))) == F.lit("Y"), F.lit(False)),
        )

    # Parse string durations into numeric fields (nullif avoids ANSI cast failure on '')
    term_digits = F.nullif(
        F.regexp_extract(F.coalesce(F.col("term"), F.lit("")), r"(\d+)", 1), F.lit("")
    )
    emp_digits = F.nullif(
        F.regexp_extract(F.coalesce(F.col("emp_length"), F.lit("")), r"(\d+)", 1),
        F.lit(""),
    )
    df = df.withColumn("term_months", term_digits.cast(IntegerType())).withColumn(
        "emp_length_years",
        F.when(F.col("emp_length").contains("< 1"), F.lit(0)).otherwise(
            emp_digits.cast(IntegerType())
        ),
    )

    df = df.fillna(IMPUTE_DEFAULTS)

    # Derive canonical servicing metrics (recoverable principal for Charged Off loans)
    df = (
        df.withColumn(
            "fico_score",
            (F.col("fico_range_low") + F.col("fico_range_high")) / F.lit(2.0),
        )
        .withColumn(
            "last_fico_score",
            (F.col("last_fico_range_low") + F.col("last_fico_range_high")) / F.lit(2.0),
        )
        .withColumn(
            "loan_balance",
            F.round(
                F.when(F.col("out_prncp") > 0, F.col("out_prncp")).otherwise(
                    F.greatest(
                        F.col("loan_amnt") - F.col("total_rec_prncp"), F.lit(0.0)
                    )
                ),
                2,
            ),
        )
        .withColumnRenamed("dti", "dti_ratio")
        .withColumn("_silver_processed_at", F.current_timestamp())
    )

    return df


def run_silver(
    input_dir: Path = BRONZE_INPUT_DIR,
    output_dir: Path = SILVER_OUTPUT_DIR,
    keep_ui: bool = False,
) -> None:
    """Execute the Silver ETL stage and write deduplicated typed Parquet."""
    if not input_dir.exists():
        raise FileNotFoundError(
            f"Bronze input not found at {input_dir}. Run `uv run python -m etl.bronze` first."
        )

    spark = build_spark_session("lendingclub-silver-etl")
    try:
        bronze_df = (
            spark.read.option("header", "true")
            .option("inferSchema", "false")
            .option("multiLine", "true")
            .option("escape", '"')
            .csv(str(input_dir))
        )
        silver_df = transform_silver(bronze_df)
        silver_df.coalesce(1).write.mode("overwrite").parquet(str(output_dir))

        # Read back persisted Silver Parquet to verify schema, counts, and null invariants
        written_df = spark.read.parquet(str(output_dir))
        total_rows = written_df.count()
        unique_ids = written_df.select("loan_id").distinct().count()
        null_exprs = [
            F.sum(F.when(F.col(c).isNull(), 1).otherwise(0)).alias(c)
            for c in CRITICAL_NON_NULL_COLS
        ]
        null_counts = written_df.select(null_exprs).collect()[0].asDict()

        print(
            f"Silver layer written to {output_dir} "
            f"({total_rows} rows, {unique_ids} unique loan_ids)"
        )
        print(f"Critical column null counts: {null_counts}")
        written_df.groupBy("loan_status").agg(
            F.count("*").alias("count"),
            F.round(F.avg("loan_balance"), 2).alias("avg_loan_balance"),
            F.round(F.avg("dti_ratio"), 2).alias("avg_dti"),
            F.round(F.avg("fico_score"), 1).alias("avg_fico"),
        ).orderBy(F.desc("count")).show(truncate=False)

        wait_for_spark_ui(spark, keep_ui=keep_ui)
    finally:
        spark.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Silver ETL stage.")
    parser.add_argument(
        "--keep-ui",
        action="store_true",
        help="Keep Spark Web UI alive after completion until Enter is pressed.",
    )
    args = parser.parse_args()
    run_silver(keep_ui=args.keep_ui)
