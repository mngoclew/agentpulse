from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from delta import configure_spark_with_delta_pip
from delta.tables import DeltaTable


SILVER = "data/streaming/silver/spans"
GOLD = "data/streaming/gold/agg_minute_metrics"
CHECKPOINT = "data/streaming/checkpoints/gold_minute_metrics"


# 1. Initialize Spark

builder = (
    SparkSession.builder
    .appName("AgentPulse-Streaming-Gold")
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

spark = configure_spark_with_delta_pip(builder).getOrCreate()
spark.sparkContext.setLogLevel("WARN")


# 2. Read Silver streaming data

spans = (
    spark.readStream
    .format("delta")
    .option("withEventTimeOrder", "true")
    .load(SILVER)
)


# 3. Apply watermark and time windows

windowed = (
    spans
    .withWatermark("replayed_at", "2 minutes")
    .groupBy(
        F.window("replayed_at", "1 minute")
    )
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


# 4. Calculate Gold metrics

metrics = (
    windowed
    .select(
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


# 5. Upsert window metrics into Gold

def update_gold(batch_df, batch_id):

    if batch_df.isEmpty():
        return

    if not DeltaTable.isDeltaTable(spark, GOLD):

        batch_df.write \
            .format("delta") \
            .mode("errorifexists") \
            .save(GOLD)

    else:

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


# 6. Start streaming query

query = (
    metrics.writeStream
    .foreachBatch(update_gold)
    .outputMode("update")
    .option("checkpointLocation", CHECKPOINT)
    .trigger(availableNow=True)
    .start()
)

query.awaitTermination()


# 7. Read Gold output

gold = spark.read.format("delta").load(GOLD)

gold.orderBy("window_start").show(
    20,
    truncate=False
)


# 8. Validate Gold metrics

silver_count = (
    spark.read.format("delta")
    .load(SILVER)
    .count()
)

gold_summary = gold.agg(
    F.sum("total_spans").alias("total_spans"),

    F.count("*").alias("total_windows"),

    F.countDistinct(
        "window_start",
        "window_end"
    ).alias("unique_windows")
).first()


late_events = sum(
    operator.get("numRowsDroppedByWatermark", 0)
    for progress in query.recentProgress
    for operator in progress.get("stateOperators", [])
)


print("\nGOLD STREAMING VALIDATION")
print("Silver events:", silver_count)
print("Aggregated events:", gold_summary["total_spans"])
print("Total windows:", gold_summary["total_windows"])
print("Unique windows:", gold_summary["unique_windows"])
print("Late events dropped:", late_events)


if (
    gold_summary["total_spans"] != silver_count
    or gold_summary["total_windows"] !=
       gold_summary["unique_windows"]
    or late_events > 0
):
    spark.stop()
    raise RuntimeError("Gold reconciliation failed.")

print("Gold streaming reconciliation: PASS")

spark.stop()