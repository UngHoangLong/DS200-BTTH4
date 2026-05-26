"""
Câu 4: Phân tích số lượng đơn hàng nhóm theo năm, tháng đặt hàng.
        Hiển thị theo năm tăng dần, tháng giảm dần.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import get_spark, load_csv, save_result
from pyspark.sql.functions import col, count, year, month, to_timestamp


def main():
    spark = get_spark("Q4 - Orders by Year & Month")

    orders = load_csv(spark, "Orders.csv")

    # Ép kiểu timestamp (inferSchema đôi khi đọc là string do định dạng "yyyy-MM-dd HH:mm")
    orders = orders.withColumn(
        "Order_Purchase_Timestamp",
        to_timestamp("Order_Purchase_Timestamp", "yyyy-MM-dd HH:mm"),
    )

    result = (
        orders
        .withColumn("Year",  year("Order_Purchase_Timestamp"))
        .withColumn("Month", month("Order_Purchase_Timestamp"))
        .groupBy("Year", "Month")
        .agg(count("Order_ID").alias("Order_Count"))
        .orderBy(col("Year").asc(), col("Month").desc())
    )

    save_result(result, "q04")

    spark.stop()


if __name__ == "__main__":
    main()
