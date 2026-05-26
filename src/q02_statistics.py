"""
Câu 2: Thống kê tổng số đơn hàng, số lượng khách hàng và người bán.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import get_spark, load_csv, save_result
from pyspark.sql.functions import countDistinct


def main():
    spark = get_spark("Q2 - Statistics")

    orders      = load_csv(spark, "Orders.csv")
    customers   = load_csv(spark, "Customer_List.csv")
    order_items = load_csv(spark, "Order_Items.csv")

    total_orders    = orders.select(countDistinct("Order_ID")).first()[0]
    total_customers = customers.select(countDistinct("Subscriber_ID")).first()[0]
    total_sellers   = order_items.select(countDistinct("Seller_ID")).first()[0]

    result = spark.createDataFrame(
        [
            ("Tổng số đơn hàng",   int(total_orders)),
            ("Tổng số khách hàng", int(total_customers)),
            ("Tổng số người bán",  int(total_sellers)),
        ],
        ["Metric", "Value"],
    )
    save_result(result, "q02")

    spark.stop()


if __name__ == "__main__":
    main()
