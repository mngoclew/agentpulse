from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from delta import configure_spark_with_delta_pip
from delta.tables import DeltaTable

SILVER = "data/streaming/silver/spans"
QUARANTINE = "data/streaming/quarantine/spans"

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
    spark = df.sparkSession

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


