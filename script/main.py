import os
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, to_timestamp, hour, dayofweek, month
import matplotlib.pyplot as plt

# Create Spark session
spark = SparkSession.builder \
    .appName("WATTS_Smart_Energy_Analytics") \
    .getOrCreate()

print("Spark Version:", spark.version)



df_raw = spark.read.csv(PJM_Load_hourly.csv, header=True, inferSchema=True)

df_raw.show(5)

# -------------------------
# Data Cleaning
# -------------------------

df_clean = df_raw.withColumn("PJM_Load", col("PJM_Load").cast("double"))

df_clean = df_clean.withColumn(
    "Datetime",
    to_timestamp("Datetime", "yyyy-MM-dd HH:mm:ss")
)

df_clean = df_clean.filter(
    col("PJM_Load").isNotNull() &
    col("Datetime").isNotNull()
)

# Drop unused columns
columns_to_drop = [
"AEP","COMED","DAYTON","DEOK","DOM","DUQ","EKPC","FE","NI","PJME","PJMW"
]

existing_cols = [c for c in columns_to_drop if c in df_clean.columns]

df_clean = df_clean.drop(*existing_cols)

# -------------------------
# Feature Engineering
# -------------------------

df_clean = df_clean.withColumn("Hour", hour("Datetime")) \
                   .withColumn("Day", dayofweek("Datetime")) \
                   .withColumn("Month", month("Datetime"))

df_clean.select("Datetime","PJM_Load","Hour","Day","Month").show(10)

# -------------------------
# Peak Usage Hour
# -------------------------

print("Peak Usage Hour")

df_clean.groupBy("Hour") \
        .avg("PJM_Load") \
        .orderBy("avg(PJM_Load)", ascending=False) \
        .show()

# -------------------------
# Visualization
# -------------------------

pdf_hour = df_clean.groupBy("Hour").avg("PJM_Load").orderBy("Hour").toPandas()

plt.figure(figsize=(10,5))
plt.plot(pdf_hour['Hour'], pdf_hour['avg(PJM_Load)'], marker='o')

plt.title("Average Load by Hour")
plt.xlabel("Hour")
plt.ylabel("Average PJM Load")

plt.grid(True)
plt.show()

# -------------------------
# Dataset Size
# -------------------------

total_rows = df_clean.count()
total_columns = len(df_clean.columns)

print("Total Rows:", total_rows)
print("Total Columns:", total_columns)

print("Data cleaning and analysis completed!")