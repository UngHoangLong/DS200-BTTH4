"""
Câu 9: Nhóm khách hàng dựa trên:
        - Số lượng đơn hàng (Order_Count)
        - Giá trị trung bình của đơn hàng (Avg_Order_Value)
        - Tần suất mua sắm (Purchase_Frequency: đơn hàng / tháng)

        Phân khúc dựa trên phân vị (quantile-based segmentation).
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import get_spark, load_csv, save_result
from pyspark.sql.functions import (
    col, count, avg, sum as spark_sum,
    round as spark_round, datediff,
    max as spark_max, min as spark_min,
    to_timestamp, when,
)


def main():
    spark = get_spark("Q9 - Customer Segmentation")

    orders      = load_csv(spark, "Orders.csv")
    order_items = load_csv(spark, "Order_Items.csv")

    # Parse timestamp
    orders = orders.withColumn(
        "Order_Purchase_Timestamp",
        to_timestamp("Order_Purchase_Timestamp", "yyyy-MM-dd HH:mm"),
    )

    # Tổng giá trị mỗi đơn hàng
    order_value = (
        order_items
        .groupBy("Order_ID")
        .agg(
            spark_sum(col("Price") + col("Freight_Value")).alias("Order_Value"),
        )
    )

    # Join và tính chỉ số theo khách hàng
    customer_metrics = (
        orders
        .filter(col("Order_Status") != "canceled")
        .join(order_value, on="Order_ID", how="left")
        .groupBy("Customer_Trx_ID")
        .agg(
            count("Order_ID").alias("Order_Count"),
            spark_round(avg("Order_Value"), 2).alias("Avg_Order_Value"),
            spark_max("Order_Purchase_Timestamp").alias("Last_Order"),
            spark_min("Order_Purchase_Timestamp").alias("First_Order"),
        )
        .withColumn(
            "Days_Active",
            datediff(col("Last_Order"), col("First_Order")),
        )
        # Tần suất: đơn hàng trên 30 ngày (tránh chia cho 0)
        .withColumn(
            "Purchase_Frequency",
            spark_round(
                col("Order_Count") / ((col("Days_Active") + 1) / 30.0),
                4,
            ),
        )
    )

    # Tính ngưỡng phân vị (33rd, 66th percentile)
    q_orders = customer_metrics.approxQuantile("Order_Count",    [0.33, 0.66], 0.01)
    q_value  = customer_metrics.approxQuantile("Avg_Order_Value", [0.33, 0.66], 0.01)
    q_freq   = customer_metrics.approxQuantile("Purchase_Frequency", [0.33, 0.66], 0.01)

    q1_o, q2_o = q_orders
    q1_v, q2_v = q_value
    q1_f, q2_f = q_freq

    result = (
        customer_metrics
        .withColumn(
            "Frequency_Segment",
            when(col("Purchase_Frequency") >= q2_f, "High Frequency")
            .when(col("Purchase_Frequency") >= q1_f, "Medium Frequency")
            .otherwise("Low Frequency"),
        )
        .withColumn(
            "Value_Segment",
            when(col("Avg_Order_Value") >= q2_v, "High Value")
            .when(col("Avg_Order_Value") >= q1_v, "Medium Value")
            .otherwise("Low Value"),
        )
    )

    # Tổng hợp số lượng theo phân khúc
    summary = (
        result
        .groupBy("Frequency_Segment", "Value_Segment")
        .agg(
            count("*").alias("Customer_Count"),
            spark_round(avg("Avg_Order_Value"), 2).alias("Avg_Order_Value"),
            spark_round(avg("Order_Count"), 2).alias("Avg_Order_Count"),
        )
        .orderBy("Frequency_Segment", "Value_Segment")
    )
    save_result(summary, "q09_summary")

    save_result(
        result.select(
            "Customer_Trx_ID", "Order_Count", "Avg_Order_Value",
            "Days_Active", "Purchase_Frequency",
            "Frequency_Segment", "Value_Segment",
        ),
        "q09",
    )

    spark.stop()


if __name__ == "__main__":
    main()
