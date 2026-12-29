import pyspark

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from delta import configure_spark_with_delta_pip


TOPIC = "agentpulse.spans.v1"
BRONZE_PATH = "data/streaming/bronze/spans"
CHECKPOINT_PATH = "data/streaming/checkpoints/bronze_spans"


# 1. Configure Spark with Delta Lake

builder = (
    SparkSession.builder
    .appName("AgentPulse-Streaming-Bronze")
    .master("local[2]")
    .config(
        "spark.sql.extensions",
        "io.delta.sql.DeltaSparkSessionExtension"
    )
    .config(
        "spark.sql.catalog.spark_catalog",
        "org.apache.spark.sql.delta.catalog.DeltaCatalog"
    )
    .config("spark.sql.session.timeZone", "UTC")
    .config("spark.sql.shuffle.partitions", "4")
)


# 2. Add Kafka connector

kafka_package = (
    "org.apache.spark:spark-sql-kafka-0-10_2.13:"
    + pyspark.__version__
)

spark = configure_spark_with_delta_pip(
    builder,
    extra_packages=[kafka_package]
).getOrCreate()

spark.sparkContext.setLogLevel("WARN")


# 3. Read streaming data from Kafka

kafka_stream = (
    spark.readStream
    .format("kafka")
    .option("kafka.bootstrap.servers", "127.0.0.1:9092")
    .option("subscribe", TOPIC)
    .option("startingOffsets", "earliest")
    .option("maxOffsetsPerTrigger", 5000)
    .option("failOnDataLoss", "true")
    .load()
)


# 4. Preserve raw events and Kafka metadata

bronze = kafka_stream.select(
    F.col("key").cast("string").alias("kafka_key"),
    F.col("value").cast("string").alias("raw_json"),
    F.col("topic"),
    F.col("partition"),
    F.col("offset"),
    F.col("timestamp").alias("kafka_timestamp"),
    F.current_timestamp().alias("ingested_at")
)


# 5. Write streaming data to Delta Lake

query = (
    bronze.writeStream
    .format("delta")
    .outputMode("append")
    .option("checkpointLocation", CHECKPOINT_PATH)
    .trigger(availableNow=True)
    .start(BRONZE_PATH)
)

query.awaitTermination()


# 6. Validate Bronze output

result = spark.read.format("delta").load(BRONZE_PATH)

validation = result.agg(
    F.count("*").alias("total_records"),
    F.countDistinct(
        "topic", "partition", "offset"
    ).alias("unique_kafka_offsets"),
    F.count(
        F.when(F.col("raw_json").isNull(), 1)
    ).alias("null_payloads")
).first()

print("\nBRONZE STREAMING VALIDATION")
print("Total records:", validation["total_records"])
print("Unique Kafka offsets:", validation["unique_kafka_offsets"])
print("Null payloads:", validation["null_payloads"])


if (
    validation["total_records"] == 0
    or validation["total_records"] != validation["unique_kafka_offsets"]
    or validation["null_payloads"] > 0
):
    spark.stop()
    raise RuntimeError("Bronze streaming validation failed.")


# 7. Inspect partition distribution

result.groupBy("partition").count().orderBy("partition").show()

print("Bronze streaming validation: PASS")

spark.stop()