"""
Câu 1: Đọc dữ liệu từ các file CSV, sử dụng tự suy ra kiểu dữ liệu cho mỗi cột.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import get_spark, save_result, DATA_DIR


def main():
    spark = get_spark("Q1 - Load Data")

    files = {
        "Orders":        "Orders.csv",
        "Customer_List": "Customer_List.csv",
        "Order_Items":   "Order_Items.csv",
        "Products":      "Products.csv",
        "Order_Reviews": "Order_Reviews.csv",
    }

    rows = []
    for table_name, filename in files.items():
        # Dùng inferSchema=true để tự suy ra kiểu dữ liệu theo yêu cầu câu 1
        df = (
            spark.read
            .option("header", "true")
            .option("inferSchema", "true")
            .option("sep", ";")
            .csv(f"{DATA_DIR}/{filename}")
        )
        # Xử lý BOM
        if df.columns[0].startswith("﻿"):
            df = df.withColumnRenamed(df.columns[0], df.columns[0].lstrip("﻿"))

        row_count = df.count()
        for field in df.schema.fields:
            rows.append((table_name, filename, field.name, str(field.dataType), row_count))

    schema_df = spark.createDataFrame(
        rows,
        ["Table_Name", "File_Name", "Column_Name", "Data_Type", "Row_Count"],
    )
    save_result(schema_df, "q01")

    spark.stop()


if __name__ == "__main__":
    main()
