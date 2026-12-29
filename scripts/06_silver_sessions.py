from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from delta import configure_spark_with_delta_pip

# Initialize Spark with Delta Lake
builder = SparkSession.builder \
    .appName("AgentPulse-Silver-Sessions") \
    .master("local[2]") \
    .config("spark.sql.extensions",
            "io.delta.sql.DeltaSparkSessionExtension") \
    .config("spark.sql.catalog.spark_catalog",
            "org.apache.spark.sql.delta.catalog.DeltaCatalog") \
    .config("spark.sql.session.timeZone", "UTC")

spark = configure_spark_with_delta_pip(builder).getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

# Read Bronze data
df = spark.read.parquet("data/raw/data/train")

# Create cleaned session-level table
sessions = df.drop("spans") \
    .withColumn(
        "collected_at_utc",
        F.try_to_timestamp("collected_at")
    )

# Write Silver table
sessions.write \
    .format("delta") \
    .mode("overwrite") \
    .save("data/silver/sessions")

# Read and validate output
result = spark.read.format("delta").load(
    "data/silver/sessions"
)

result.agg(
    F.count("*").alias("total_sessions"),

    F.countDistinct("session_id")
        .alias("unique_sessions"),

    F.count(F.when(F.col("collected_at_utc").isNull(), 1))
        .alias("null_timestamps")
).show()

spark.stop()