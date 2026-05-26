import io
import os
from contextlib import redirect_stdout
from pyspark.sql import SparkSession

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")


def get_spark(app_name="DS200_BTTH4"):
    spark = (
        SparkSession.builder
        .appName(app_name)
        .master("local[*]")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.ansi.enabled", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


def load_csv(spark, filename):
    path = os.path.join(DATA_DIR, filename)
    df = (
        spark.read
        .option("header", "true")
        .option("inferSchema", "true")
        .option("sep", ";")
        .csv(path)
    )
    # Strip BOM from first column name if present
    cols = df.columns
    if cols and cols[0].startswith("﻿"):
        df = df.withColumnRenamed(cols[0], cols[0].lstrip("﻿"))
    return df


def save_result(df, q_name):
    out_dir = os.path.join(RESULTS_DIR, q_name)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "result.txt")

    buf = io.StringIO()
    with redirect_stdout(buf):
        df.show(10_000, truncate=False)

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(buf.getvalue())

    print(f"[{q_name}] Kết quả đã lưu tại: {out_path}")
