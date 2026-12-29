import pyspark

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from delta import configure_spark_with_delta_pip
from delta.tables import DeltaTable

from stream_silver_logic import process_batch


TOPIC = "agentpulse.spans.v1"

BRONZE = "data/streaming/bronze/spans"
SILVER = "data/streaming/silver/spans"
GOLD = "data/streaming/gold/agg_minute_metrics"

CHECKPOINT = "data/streaming/checkpoints"


# 1. Initialize shared SparkSession

builder = (
    SparkSession.builder
    .appName("AgentPulse-Live-Pipeline")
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

kafka_package = (
    "org.apache.spark:spark-sql-kafka-0-10_2.13:"
    + pyspark.__version__
)

spark = configure_spark_with_delta_pip(
    builder,
    extra_packages=[kafka_package]
).getOrCreate()

spark.sparkContext.setLogLevel("WARN")


# 2. Bronze streaming query

def start_bronze():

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

    bronze = kafka_stream.select(
        F.col("key").cast("string").alias("kafka_key"),
        F.col("value").cast("string").alias("raw_json"),
        "topic",
        "partition",
        "offset",
        F.col("timestamp").alias("kafka_timestamp"),
        F.current_timestamp().alias("ingested_at")
    )

    return (
        bronze.writeStream
        .queryName("agentpulse_bronze")
        .format("delta")
        .outputMode("append")
        .option(
            "checkpointLocation",
            f"{CHECKPOINT}/bronze_spans"
        )
        .trigger(processingTime="10 seconds")
        .start(BRONZE)
    )


# 3. Silver streaming query

def start_silver():

    bronze_stream = (
        spark.readStream
        .format("delta")
        .option("maxFilesPerTrigger", 5)
        .load(BRONZE)
    )

    return (
        bronze_stream.writeStream
        .queryName("agentpulse_silver")
        .foreachBatch(process_batch)
        .outputMode("append")
        .option(
            "checkpointLocation",
            f"{CHECKPOINT}/silver_spans"
        )
        .trigger(processingTime="15 seconds")
        .start()
    )


# 4. Gold MERGE function

def update_gold(batch_df, batch_id):

    if batch_df.isEmpty():
        return

    target = DeltaTable.forPath(spark, GOLD)

    target.alias("t").merge(
        batch_df.alias("s"),
        """
        t.window_start = s.window_start AND
        t.window_end = s.window_end
        """
    ).whenMatchedUpdateAll() \
     .whenNotMatchedInsertAll() \
     .execute()

    print(f"Gold micro-batch {batch_id}: completed")


# 5. Gold streaming query

def start_gold():

    spans = (
        spark.readStream
        .format("delta")
        .option("withEventTimeOrder", "true")
        .load(SILVER)
    )

    windowed = (
        spans
        .withWatermark("replayed_at", "2 minutes")
        .groupBy(F.window("replayed_at", "1 minute"))
        .agg(
            F.count("*").alias("total_spans"),

            F.count(
                F.when(F.col("status_code") == 2, 1)
            ).alias("error_spans"),

            F.avg("duration_ms").alias("avg_duration_ms"),

            F.max("duration_ms").alias("max_duration_ms"),

            F.sum(
                F.coalesce(F.col("input_tokens"), F.lit(0))
            ).alias("total_input_tokens"),

            F.sum(
                F.coalesce(F.col("output_tokens"), F.lit(0))
            ).alias("total_output_tokens"),

            F.count(
                F.when(
                    F.col("input_tokens").isNotNull() |
                    F.col("output_tokens").isNotNull(),
                    1
                )
            ).alias("token_reported_spans")
        )
    )

    metrics = (
        windowed.select(
            F.col("window.start").alias("window_start"),
            F.col("window.end").alias("window_end"),
            "total_spans",
            "error_spans",
            "avg_duration_ms",
            "max_duration_ms",
            "total_input_tokens",
            "total_output_tokens",
            "token_reported_spans"
        )
        .withColumn(
            "error_rate_pct",
            F.col("error_spans") /
            F.col("total_spans") * 100
        )
    )

    return (
        metrics.writeStream
        .queryName("agentpulse_gold")
        .foreachBatch(update_gold)
        .outputMode("update")
        .option(
            "checkpointLocation",
            f"{CHECKPOINT}/gold_minute_metrics"
        )
        .trigger(processingTime="15 seconds")
        .start()
    )


# 6. Start all streaming queries

queries = []

try:

    queries.append(start_bronze())
    queries.append(start_silver())
    queries.append(start_gold())

    print("\nAGENTPULSE LIVE PIPELINE STARTED")

    for query in queries:
        print(f"{query.name}: ACTIVE")

    print("\nListening for incoming Kafka events...")
    print("Press Ctrl+C to stop the pipeline.")

    spark.streams.awaitAnyTermination()

except KeyboardInterrupt:

    print("\nStopping streaming pipeline...")

finally:

    for query in reversed(queries):

        if query.isActive:
            query.stop()

    spark.stop()

    print("Pipeline stopped.")