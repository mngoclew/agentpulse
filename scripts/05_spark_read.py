from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# Initialize Spark
spark = SparkSession.builder \
    .appName("AgentPulse") \
    .master("local[2]") \
    .getOrCreate()

# Read all Parquet files
df = spark.read.parquet("data/raw/data/train")

# Inspect selected columns
df.select(
    "session_id",
    "benchmark",
    "status",
    "total_tokens"
).show(5, truncate=False)

# Validate session uniqueness
df.agg(
    F.count("*").alias("total_rows"),
    F.countDistinct("session_id").alias("unique_sessions")
).show()

spark.stop()