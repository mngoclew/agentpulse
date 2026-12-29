from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from delta import configure_spark_with_delta_pip

# Initialize Spark
builder = SparkSession.builder \
    .appName("AgentPulse-Model-Mart") \
    .master("local[2]") \
    .config("spark.sql.extensions",
            "io.delta.sql.DeltaSparkSessionExtension") \
    .config("spark.sql.catalog.spark_catalog",
            "org.apache.spark.sql.delta.catalog.DeltaCatalog") \
    .config("spark.sql.session.timeZone", "UTC") \
    .config("spark.sql.shuffle.partitions", "8")

spark = configure_spark_with_delta_pip(builder).getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

# Read Gold tables
def read_gold(name):
    return spark.read.format("delta").load(
        f"data/gold/{name}"
    )

sessions = read_gold("fact_sessions")
spans = read_gold("fact_spans")
bridge = read_gold("bridge_session_model")
dim_model = read_gold("dim_model")

# 1. Select spans with model information
model_spans = spans.filter(
    F.col("model_key").isNotNull()
)

# 2. Aggregate span-level model metrics
span_metrics = model_spans.groupBy("model_key").agg(

    F.count("*").alias("model_tagged_spans"),

    F.countDistinct("session_id")
        .alias("observed_sessions"),

    F.avg("duration_ms")
        .alias("avg_span_duration_ms"),

    F.percentile_approx("duration_ms", 0.95)
        .alias("p95_span_duration_ms"),

    F.sum("input_tokens")
        .alias("reported_input_tokens"),

    F.sum("output_tokens")
        .alias("reported_output_tokens"),

    F.count("input_tokens")
        .alias("spans_reporting_input_tokens"),

    F.count("output_tokens")
        .alias("spans_reporting_output_tokens")
)

# 3. Aggregate associated session outcomes
session_metrics = bridge.join(
    sessions.select("session_id", "success"),
    "session_id",
    "left"
).groupBy("model_key").agg(

    F.countDistinct("session_id")
        .alias("associated_sessions"),

    F.count(F.when(F.col("success") == True, 1))
        .alias("successful_sessions"),

    (F.avg(F.col("success").cast("double")) * 100)
        .alias("associated_success_rate_pct")
)

# 4. Combine model metrics
model_performance = dim_model \
    .join(span_metrics, "model_key", "left") \
    .join(session_metrics, "model_key", "left") \
    .fillna(0, subset=[
        "model_tagged_spans",
        "observed_sessions",
        "associated_sessions",
        "successful_sessions",
        "spans_reporting_input_tokens",
        "spans_reporting_output_tokens"
    ])

# 5. Validate aggregated records
validation = model_performance.agg(
    F.sum("model_tagged_spans").alias("spans"),
    F.sum("associated_sessions").alias("relationships")
).first()

if validation["spans"] != model_spans.count():
    raise RuntimeError("Model span reconciliation failed.")

if validation["relationships"] != bridge.count():
    raise RuntimeError("Bridge reconciliation failed.")

# 6. Save Gold analytics mart
model_performance.write \
    .format("delta") \
    .mode("overwrite") \
    .save("data/gold/agg_model_performance")

# Display results
model_performance.select(
    "model",
    "associated_sessions",
    "observed_sessions",
    "model_tagged_spans",
    F.round("associated_success_rate_pct", 2)
        .alias("success_rate_pct")
).orderBy(
    F.col("associated_sessions").desc()
).show(30, truncate=False)

print("Model mart rows:", model_performance.count())
print("Model reconciliation: PASS")

spark.stop()