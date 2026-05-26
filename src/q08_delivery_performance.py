"""
Câu 8: Tính toán hiệu số giữa ngày giao hàng thực tế (Order_Delivered_Carrier_Date)
        và ngày giao hàng dự kiến (Shipping_Limit_Date từ Order_Items)
        để đánh giá hiệu suất giao hàng.

        Hiệu số > 0: giao trễ (seller giao cho hãng vận chuyển sau hạn)
        Hiệu số <= 0: đúng hạn hoặc sớm hơn
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import get_spark, load_csv, save_result
from pyspark.sql.functions import (
    col, unix_timestamp, to_timestamp, avg, count,
    when, round as spark_round, min as spark_min, max as spark_max,
)


def main():
    spark = get_spark("Q8 - Delivery Performance")

    orders      = load_csv(spark, "Orders.csv")
    order_items = load_csv(spark, "Order_Items.csv")

    # Parse timestamps
    orders = orders.withColumn(
        "Order_Delivered_Carrier_Date",
        to_timestamp("Order_Delivered_Carrier_Date", "yyyy-MM-dd HH:mm"),
    )
    order_items = order_items.withColumn(
        "Shipping_Limit_Date",
        to_timestamp("Shipping_Limit_Date", "yyyy-MM-dd HH:mm"),
    )

    # Tính hiệu số theo giờ (tính chính xác cả giờ phút, không chỉ ngày)
    joined = (
        orders.select("Order_ID", "Order_Delivered_Carrier_Date")
        .join(
            order_items.select("Order_ID", "Shipping_Limit_Date"),
            on="Order_ID",
        )
        .filter(col("Order_Delivered_Carrier_Date").isNotNull())
        .withColumn(
            "Delay_Hours",
            spark_round(
                (unix_timestamp("Order_Delivered_Carrier_Date")
                 - unix_timestamp("Shipping_Limit_Date")) / 3600.0,
                2,
            ),
        )
        .withColumn(
            "Performance",
            when(col("Delay_Hours") <= 0, "Đúng hạn / Sớm").otherwise("Trễ"),
        )
    )

    # Tổng kết theo nhóm hiệu suất
    summary = (
        joined
        .groupBy("Performance")
        .agg(
            count("*").alias("Order_Count"),
            spark_round(avg("Delay_Hours"), 2).alias("Avg_Delay_Hours"),
            spark_min("Delay_Hours").alias("Min_Delay_Hours"),
            spark_max("Delay_Hours").alias("Max_Delay_Hours"),
        )
    )
    save_result(summary, "q08_summary")

    # Chi tiết từng đơn hàng
    save_result(
        joined.select(
            "Order_ID", "Shipping_Limit_Date",
            "Order_Delivered_Carrier_Date", "Delay_Hours", "Performance",
        ),
        "q08",
    )

    spark.stop()


if __name__ == "__main__":
    main()
