"""
Câu 6: Tính doanh thu (giá sản phẩm + phí vận chuyển) trong năm 2024
        và nhóm theo danh mục sản phẩm.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import get_spark, load_csv, save_result
from pyspark.sql.functions import col, year, to_timestamp, sum as spark_sum, round as spark_round


def main():
    spark = get_spark("Q6 - Revenue 2024 by Category")

    orders      = load_csv(spark, "Orders.csv")
    order_items = load_csv(spark, "Order_Items.csv")
    products    = load_csv(spark, "Products.csv")

    # Parse timestamp và lọc năm 2024
    orders = orders.withColumn(
        "Order_Purchase_Timestamp",
        to_timestamp("Order_Purchase_Timestamp", "yyyy-MM-dd HH:mm"),
    )
    orders_2024 = orders.filter(year("Order_Purchase_Timestamp") == 2024)

    result = (
        orders_2024.select("Order_ID")
        .join(order_items, on="Order_ID")
        .join(
            products.select("Product_ID", "Product_Category_Name"),
            on="Product_ID",
        )
        .withColumn("Revenue", col("Price") + col("Freight_Value"))
        .groupBy("Product_Category_Name")
        .agg(
            spark_round(spark_sum("Revenue"), 2).alias("Total_Revenue"),
            spark_round(spark_sum("Price"), 2).alias("Total_Price"),
            spark_round(spark_sum("Freight_Value"), 2).alias("Total_Freight"),
        )
        .orderBy(col("Total_Revenue").desc())
    )

    save_result(result, "q06")

    spark.stop()


if __name__ == "__main__":
    main()
