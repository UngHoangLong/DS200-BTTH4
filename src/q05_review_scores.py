"""
Câu 5: Thống kê điểm đánh giá trung bình, số lượng đánh giá theo từng mức (1-5).
        Xử lý các giá trị ngoại lệ và NULL trong cột Review_Score.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import get_spark, load_csv, save_result, DATA_DIR
from pyspark.sql.functions import col, count, avg, floor, round as spark_round
import os


def main():
    spark = get_spark("Q5 - Review Scores")

    # Đọc không dùng inferSchema để tránh lỗi merge LongType vs DoubleType
    # khi các partition infer ra kiểu khác nhau
    reviews = (
        spark.read
        .option("header", "true")
        .option("sep", ";")
        .csv(os.path.join(DATA_DIR, "Order_Reviews.csv"))
    )
    # Xử lý BOM ở tên cột đầu tiên nếu có
    if reviews.columns[0].startswith("﻿"):
        reviews = reviews.withColumnRenamed(
            reviews.columns[0], reviews.columns[0].lstrip("﻿")
        )

    total = reviews.count()

    # Cast sang double: chuỗi không phải số → NULL
    reviews = reviews.withColumn("_rs", col("Review_Score").cast("double"))

    # Đếm NULL gốc + giá trị không parse được
    null_count = reviews.filter(col("_rs").isNull()).count()

    # Đếm ngoại lệ: không NULL nhưng ngoài 1-5 hoặc không phải số nguyên
    outlier_count = reviews.filter(
        col("_rs").isNotNull()
        & ((col("_rs") < 1) | (col("_rs") > 5) | (col("_rs") != floor(col("_rs"))))
    ).count()

    # Lọc hợp lệ: trong khoảng 1-5 VÀ là số nguyên
    valid = (
        reviews
        .filter(col("_rs").isNotNull())
        .filter((col("_rs") >= 1) & (col("_rs") <= 5))
        .filter(col("_rs") == floor(col("_rs")))
        .withColumn("Review_Score", col("_rs").cast("integer"))
    )

    # Thống kê chất lượng dữ liệu
    avg_score = valid.agg(
        spark_round(avg("Review_Score"), 2).alias("Average_Review_Score")
    ).first()[0]

    # Dùng str() để đồng nhất kiểu, tránh lỗi LongType vs DoubleType
    quality_summary = spark.createDataFrame(
        [
            ("Tổng số đánh giá",         str(total)),
            ("Giá trị NULL",             str(null_count)),
            ("Giá trị ngoại lệ (<1/>5)", str(outlier_count)),
            ("Giá trị hợp lệ (1-5)",     str(total - null_count - outlier_count)),
            ("Điểm trung bình",          str(round(avg_score, 2))),
        ],
        ["Metric", "Value"],
    )
    save_result(quality_summary, "q05_summary")

    # Phân phối theo từng mức điểm
    score_dist = (
        valid
        .groupBy("Review_Score")
        .agg(count("Review_ID").alias("Count"))
        .orderBy("Review_Score")
    )
    save_result(score_dist, "q05")

    spark.stop()


if __name__ == "__main__":
    main()
