from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from delta import configure_spark_with_delta_pip
from delta.tables import DeltaTable


BRONZE = "data/streaming/bronze/spans"
SILVER = "data/streaming/silver/spans"
QUARANTINE = "data/streaming/quarantine/spans"
CHECKPOINT = "data/streaming/checkpoints/silver_spans"


# 1. Initialize Spark

builder = (
    SparkSession.builder
    .appName("AgentPulse-Streaming-Silver")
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


# 2. Define event schema

schema = """
    session_id STRING,
    span_index INT,
    trace_id STRING,
    span_id STRING,
    parent_span_id STRING,
    span_name STRING,
    span_kind STRING,
    start_time STRING,
    end_time STRING,
    status_code INT,
    operation STRING,
    model STRING,
    input_tokens LONG,
    output_tokens LONG,
    actor_role STRING,
    duration_ms DOUBLE,
    event_id STRING,
    schema_version INT,
    replayed_at STRING,
    _corrupt_record STRING
"""


# 3. Parse JSON and validate data

def validate_events(df):

    parsed = (
        df.withColumn(
            "event",
            F.from_json(
                "raw_json",
                schema,
                {
                    "mode": "PERMISSIVE",
                    "columnNameOfCorruptRecord": "_corrupt_record"
                }
            )
        )
        .select("*", "event.*")
        .drop("event")
        .withColumn(
            "start_time",
            F.try_to_timestamp("start_time")
        )
        .withColumn(
            "end_time",
            F.try_to_timestamp("end_time")
        )
        .withColumn(
            "replayed_at",
            F.try_to_timestamp("replayed_at")
        )
    )

    missing_id = F.lit(False)

    for name in [
        "event_id", "session_id", "trace_id", "span_id"
    ]:
        missing_id = missing_id | (
            F.col(name).isNull() |
            (F.trim(F.col(name)) == "")
        )

    return parsed.withColumn(
        "dq_error",

        F.when(
            F.col("raw_json").isNull() |
            F.col("_corrupt_record").isNotNull(),
            "INVALID_JSON"
        )
        .when(
            missing_id,
            "MISSING_IDENTIFIER"
        )
        .when(
            F.col("schema_version").isNull() |
            (F.col("schema_version") != 1),
            "INVALID_SCHEMA_VERSION"
        )
        .when(
            F.col("event_id") !=
            F.concat_ws(":", "trace_id", "span_id"),
            "INVALID_EVENT_ID"
        )
        .when(
            ~F.col("kafka_key").eqNullSafe(
                F.col("session_id")
            ),
            "INVALID_KAFKA_KEY"
        )
        .when(
            F.col("start_time").isNull() |
            F.col("end_time").isNull() |
            F.col("replayed_at").isNull(),
            "INVALID_TIMESTAMP"
        )
        .when(
            F.col("end_time") < F.col("start_time"),
            "INVALID_TIME_ORDER"
        )
        .when(
            F.col("duration_ms").isNull() |
            F.isnan("duration_ms") |
            (F.col("duration_ms") < 0) |
            (F.col("duration_ms") == float("inf")),
            "INVALID_DURATION"
        )
        .when(
            (F.col("input_tokens") < 0) |
            (F.col("output_tokens") < 0),
            "NEGATIVE_TOKEN_USAGE"
        )
        .otherwise(F.lit(None).cast("string"))
    )


# 4. Insert-only Delta MERGE

def merge_insert(df, path, condition):

    if not DeltaTable.isDeltaTable(spark, path):

        df.write.format("delta") \
            .mode("errorifexists") \
            .save(path)

    elif not df.isEmpty():

        target = DeltaTable.forPath(spark, path)

        target.alias("t").merge(
            df.alias("s"),
            condition
        ).whenNotMatchedInsertAll().execute()


# 5. Process each micro-batch

def process_batch(batch_df, batch_id):

    checked = validate_events(batch_df).persist()

    try:

        # Valid records

        valid = checked.filter(
            F.col("dq_error").isNull()
        )

        # Deduplicate within the micro-batch

        w = Window.partitionBy("event_id").orderBy(
            "kafka_timestamp",
            "partition",
            "offset"
        )

        valid = (
            valid.withColumn(
                "rn", F.row_number().over(w)
            )
            .filter(F.col("rn") == 1)
            .drop(
                "rn",
                "raw_json",
                "_corrupt_record",
                "dq_error"
            )
        )

        # Deduplicate against existing Silver data

        merge_insert(
            valid,
            SILVER,
            "t.event_id = s.event_id"
        )

        # Quarantine invalid records

        rejected = checked.filter(
            F.col("dq_error").isNotNull()
        ).select(
            "topic",
            "partition",
            "offset",
            "kafka_key",
            "raw_json",
            "ingested_at",
            "dq_error"
        ).dropDuplicates([
            "topic", "partition", "offset"
        ])

        merge_insert(
            rejected,
            QUARANTINE,
            """
            t.topic = s.topic AND
            t.partition = s.partition AND
            t.offset = s.offset
            """
        )

        print(f"Micro-batch {batch_id}: completed")

    finally:
        checked.unpersist()


# 6. Read Bronze stream

bronze_stream = (
    spark.readStream
    .format("delta")
    .option("maxFilesPerTrigger", 5)
    .load(BRONZE)
)


# 7. Start Silver streaming job

query = (
    bronze_stream.writeStream
    .foreachBatch(process_batch)
    .outputMode("append")
    .option("checkpointLocation", CHECKPOINT)
    .trigger(availableNow=True)
    .start()
)

query.awaitTermination()


# 8. Validate Silver output

silver = spark.read.format("delta").load(SILVER)
quarantine = spark.read.format("delta").load(QUARANTINE)

expected = validate_events(
    spark.read.format("delta").load(BRONZE)
).agg(
    F.count("*").alias("bronze_rows"),

    F.count(
        F.when(F.col("dq_error").isNull(), 1)
    ).alias("valid_messages"),

    F.countDistinct(
        F.when(
            F.col("dq_error").isNull(),
            F.col("event_id")
        )
    ).alias("expected_unique"),

    F.count(
        F.when(F.col("dq_error").isNotNull(), 1)
    ).alias("rejected")
).first()

silver_count = silver.count()

unique_count = silver.select(
    "event_id"
).distinct().count()

quarantine_count = quarantine.count()

print("\nSILVER STREAMING VALIDATION")
print("Bronze records:", expected["bronze_rows"])
print("Silver records:", silver_count)
print("Unique events:", unique_count)
print("Quarantined records:", quarantine_count)
print(
    "Duplicate events excluded:",
    expected["valid_messages"] - expected["expected_unique"]
)

if (
    silver_count != unique_count
    or silver_count != expected["expected_unique"]
    or quarantine_count != expected["rejected"]
):
    spark.stop()
    raise RuntimeError("Silver reconciliation failed.")

print("Silver reconciliation: PASS")

spark.stop()