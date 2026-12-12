"""Shared local SparkSession factory and Spark Web UI helper for Medallion ETL."""

import platform
from pathlib import Path

from pyspark.sql import SparkSession


def build_spark_session(app_name: str) -> SparkSession:
    """Create a local SparkSession configured for Windows or Linux execution."""
    builder = (
        SparkSession.builder.master("local[*]")
        .appName(app_name)
        .config("spark.sql.shuffle.partitions", "8")
    )
    if platform.system() == "Windows":
        bare_fs_jar = (
            Path.home()
            / ".ivy2.5.2"
            / "jars"
            / "com.sparkutils_hadoop-bare-naked-local-fs-0.2.0.jar"
        )
        if bare_fs_jar.exists():
            builder = builder.config(
                "spark.driver.extraClassPath", str(bare_fs_jar)
            ).config(
                "spark.hadoop.fs.file.impl",
                "com.globalmentor.apache.hadoop.fs.BareLocalFileSystem",
            )

    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark


def wait_for_spark_ui(spark: SparkSession, keep_ui: bool) -> None:
    """Optionally pause before stopping Spark so the user can inspect the Spark Web UI."""
    if not keep_ui:
        return
    ui_url = spark.sparkContext.uiWebUrl or "http://localhost:4040"
    print(f"\nSpark Web UI is live at: {ui_url}")
    input("Press Enter to stop the SparkSession and exit...")
