from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from delta import configure_spark_with_delta_pip

# Initialize Spark
builder = SparkSession.builder \
    .appName("AgentPulse-Gold-Facts") \
    .master("local[2]") \
    .config("spark.sql.extensions",
            "io.delta.sql.DeltaSparkSessionExtension") \
    .config("spark.sql.catalog.spark_catalog",
            "org.apache.spark.sql.delta.catalog.DeltaCatalog") \
    .config("spark.sql.session.timeZone", "UTC") \
    .config("spark.sql.shuffle.partitions", "8")

spark = configure_spark_with_delta_pip(builder).getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

# Read Silver tables
sessions = spark.read.format("delta").load(
    "data/silver/sessions"
)

spans = spark.read.format("delta").load(
    "data/silver/spans"
)

# Read Gold dimensions
dim_benchmark = spark.read.format("delta").load(
    "data/gold/dim_benchmark"
)

dim_harness = spark.read.format("delta").load(
    "data/gold/dim_harness"
)

dim_model = spark.read.format("delta").load(
    "data/gold/dim_model"
)

dim_date = spark.read.format("delta").load(
    "data/gold/dim_date"
).select("date_value", "date_key")

# 1. Build fact_sessions
fact_sessions = sessions \
    .join(F.broadcast(dim_benchmark), "benchmark", "left") \
    .join(F.broadcast(dim_harness), "harness", "left") \
    .withColumn(
        "date_value",
        F.to_date("collected_at_utc")
    ) \
    .join(F.broadcast(dim_date), "date_value", "left") \
    .select(
        "session_id",
        "run_id",
        "benchmark_key",
        "harness_key",
        F.col("date_key").alias("collected_date_key"),
        "benchmark_subset",
        "score",
        "success",
        "status",
        "steps",
        "action_count",
        "agent_cost",
        "benchmark_cost",
        "execution_time",
        "total_tokens",
        "max_tokens",
        "collected_at_utc"
    )

# 2. Build fact_spans
session_keys = fact_sessions.select(
    "session_id",
    "benchmark_key",
    "harness_key"
)

span_enriched = spans \
    .join(session_keys, "session_id", "left") \
    .join(F.broadcast(dim_model), "model", "left") \
    .withColumn(
        "date_value",
        F.to_date("start_time")
    ) \
    .join(F.broadcast(dim_date), "date_value", "left")

fact_spans = span_enriched.select(
    "trace_id",
    "span_id",
    "parent_span_id",
    "session_id",
    "span_index",
    "benchmark_key",
    "harness_key",
    "model_key",
    F.col("date_key").alias("start_date_key"),
    "span_name",
    "span_kind",
    "operation",
    "actor_role",
    "status_code",
    "start_time",
    "end_time",
    "duration_ms",
    "input_tokens",
    "output_tokens"
)

# 3. Build session-model bridge table
bridge_session_model = sessions.select(
    "session_id",
    F.explode("models").alias("model")
).filter(
    F.col("model").isNotNull() &
    (F.length(F.trim("model")) > 0)
).distinct().join(
    F.broadcast(dim_model),
    "model",
    "left"
).select(
    "session_id",
    "model_key"
)

# 4. Validate record counts
session_count = fact_sessions.count()
span_count = fact_spans.count()
bridge_count = bridge_session_model.count()

if session_count != sessions.count():
    raise RuntimeError("Session row count mismatch.")

if span_count != spans.count():
    raise RuntimeError("Span row count mismatch.")

# Validate required foreign keys
invalid_sessions = fact_sessions.filter(
    F.col("benchmark_key").isNull() |
    F.col("harness_key").isNull() |
    F.col("collected_date_key").isNull()
).count()

invalid_spans = fact_spans.filter(
    F.col("benchmark_key").isNull() |
    F.col("harness_key").isNull() |
    F.col("start_date_key").isNull()
).count()

invalid_models = span_enriched.filter(
    F.col("model").isNotNull() &
    (F.length(F.trim("model")) > 0) &
    F.col("model_key").isNull()
).count()

invalid_bridge = bridge_session_model.filter(
    F.col("model_key").isNull()
).count()

if any([
    invalid_sessions,
    invalid_spans,
    invalid_models,
    invalid_bridge
]):
    raise RuntimeError("Foreign key validation failed.")

# 5. Save Gold tables
tables = {
    "fact_sessions": fact_sessions,
    "fact_spans": fact_spans,
    "bridge_session_model": bridge_session_model
}

for name, df in tables.items():
    df.write \
        .format("delta") \
        .mode("overwrite") \
        .save(f"data/gold/{name}")

# Display validation results
print("\nGOLD FACT TABLE SUMMARY")
print("fact_sessions:", session_count)
print("fact_spans:", span_count)
print("bridge_session_model:", bridge_count)
print("Foreign key validation: PASS")

spark.stop()