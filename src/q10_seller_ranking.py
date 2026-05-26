"""
Câu 10: Xếp hạng các seller dựa trên tổng doanh thu và số lượng đơn hàng bán được.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import get_spark, load_csv, save_result
from pyspark.sql.functions import (
    col, sum as spark_sum, countDistinct,
    round as spark_round, dense_rank,
)
from pyspark.sql.window import Window


def main():
    spark = get_spark("Q10 - Seller Ranking")

    order_items = load_csv(spark, "Order_Items.csv")

    # Tính chỉ số theo seller
    seller_metrics = (
        order_items
        .groupBy("Seller_ID")
        .agg(
            spark_round(
                spark_sum(col("Price") + col("Freight_Value")), 2
            ).alias("Total_Revenue"),
            spark_round(spark_sum("Price"), 2).alias("Total_Price"),
            spark_round(spark_sum("Freight_Value"), 2).alias("Total_Freight"),
            countDistinct("Order_ID").alias("Total_Orders"),
        )
    )

    # Xếp hạng theo doanh thu
    window_revenue = Window.orderBy(col("Total_Revenue").desc())
    result = (
        seller_metrics
        .withColumn("Revenue_Rank", dense_rank().over(window_revenue))
        .orderBy("Revenue_Rank")
    )

    save_result(result, "q10")

    spark.stop()


if __name__ == "__main__":
    main()
