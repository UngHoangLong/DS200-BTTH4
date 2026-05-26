"""
Câu 3: Phân tích số lượng đơn hàng theo quốc gia, sắp xếp theo thứ tự giảm dần.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import get_spark, load_csv, save_result
from pyspark.sql.functions import count, col


def main():
    spark = get_spark("Q3 - Orders by Country")

    orders    = load_csv(spark, "Orders.csv")
    customers = load_csv(spark, "Customer_List.csv")

    result = (
        orders
        .join(
            customers.select("Customer_Trx_ID", "Customer_Country"),
            on="Customer_Trx_ID",
            how="left",
        )
        .groupBy("Customer_Country")
        .agg(count("Order_ID").alias("Order_Count"))
        .orderBy(col("Order_Count").desc())
    )

    save_result(result, "q03")

    spark.stop()


if __name__ == "__main__":
    main()
