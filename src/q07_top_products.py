"""
Câu 7: Xác định sản phẩm có số lượng bán ra cao nhất
        và tính điểm đánh giá trung bình cho từng sản phẩm.
"""
import io
import sys
import os
from contextlib import redirect_stdout
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import get_spark, load_csv, RESULTS_DIR
from pyspark.sql.functions import col, count, avg, round as spark_round


def main():
    spark = get_spark("Q7 - Top Products & Ratings")

    order_items   = load_csv(spark, "Order_Items.csv")
    order_reviews = load_csv(spark, "Order_Reviews.csv")
    products      = load_csv(spark, "Products.csv")

    # Lọc review hợp lệ
    valid_reviews = order_reviews.filter(
        col("Review_Score").isNotNull()
        & (col("Review_Score") >= 1)
        & (col("Review_Score") <= 5)
    ).select("Order_ID", "Review_Score")

    # Số lượng bán + điểm trung bình theo sản phẩm
    result = (
        order_items
        .join(valid_reviews, on="Order_ID", how="left")
        .groupBy("Product_ID")
        .agg(
            count("Order_Item_ID").alias("Sales_Count"),
            spark_round(avg("Review_Score"), 2).alias("Avg_Review_Score"),
        )
        .orderBy(col("Sales_Count").desc())
    )

    # Sản phẩm bán chạy nhất (kèm tên danh mục)
    top_product = (
        result.limit(1)
        .join(
            products.select("Product_ID", "Product_Category_Name"),
            on="Product_ID",
            how="left",
        )
        .select("Product_ID", "Product_Category_Name", "Sales_Count", "Avg_Review_Score")
    )

    # Ghi cả hai bảng vào một file result.txt
    def df_to_str(df, n=10_000):
        buf = io.StringIO()
        with redirect_stdout(buf):
            df.show(n, truncate=False)
        return buf.getvalue()

    out_dir = os.path.join(RESULTS_DIR, "q07")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "result.txt"), "w", encoding="utf-8") as f:
        f.write("=== Sản phẩm bán chạy nhất ===\n")
        f.write(df_to_str(top_product))
        f.write("\n=== Điểm đánh giá trung bình theo từng sản phẩm ===\n")
        f.write(df_to_str(result))

    print("[q07] Kết quả đã lưu tại:", os.path.join(out_dir, "result.txt"))

    spark.stop()


if __name__ == "__main__":
    main()
