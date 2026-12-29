from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from delta import configure_spark_with_delta_pip

# Initialize Spark
builder = SparkSession.builder \
    .appName("AgentPulse-Benchmark-Mart") \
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
dim_benchmark = read_gold("dim_benchmark")

# 1. Aggregate session-level metrics
session_metrics = sessions.groupBy("benchmark_key").agg(

    F.count("*").alias("total_sessions"),

    F.count(F.when(F.col("success") == True, 1))
        .alias("successful_sessions"),

    F.count(F.when(F.col("success") == False, 1))
        .alias("failed_sessions"),

    (F.avg(F.col("success").cast("double")) * 100)
        .alias("success_rate_pct"),

    F.avg("score").alias("avg_score"),

    F.avg("execution_time").alias("avg_execution_time"),

    F.percentile_approx("execution_time", 0.95)
        .alias("p95_execution_time"),

    F.sum("agent_cost").alias("total_agent_cost"),

    F.avg("agent_cost").alias("avg_agent_cost"),

    F.sum("total_tokens").alias("total_tokens")
)

# 2. Aggregate span-level metrics
span_metrics = spans.groupBy("benchmark_key").agg(

    F.count("*").alias("total_spans"),

    F.avg("duration_ms").alias("avg_span_duration_ms"),

    F.percentile_approx("duration_ms", 0.95)
        .alias("p95_span_duration_ms")
)

# 3. Combine aggregated metrics
benchmark_performance = session_metrics \
    .join(span_metrics, "benchmark_key", "left") \
    .join(F.broadcast(dim_benchmark), "benchmark_key", "left") \
    .fillna(0, subset=["total_spans"])

# 4. Validate totals
validation = benchmark_performance.agg(
    F.sum("total_sessions").alias("sessions"),
    F.sum("total_spans").alias("spans")
).first()

if validation["sessions"] != sessions.count():
    raise RuntimeError("Session reconciliation failed.")

if validation["spans"] != spans.count():
    raise RuntimeError("Span reconciliation failed.")

# 5. Write Gold analytics mart
benchmark_performance.write \
    .format("delta") \
    .mode("overwrite") \
    .option("overwriteSchema", "true") \
    .save("data/gold/agg_benchmark_performance")

# Display results
benchmark_performance.select(
    "benchmark",
    "total_sessions",
    "total_spans",
    F.round("success_rate_pct", 2).alias("success_rate_pct")
).orderBy(
    F.col("success_rate_pct").desc()
).show(truncate=False)

print("Gold mart rows:", benchmark_performance.count())
print("Record reconciliation: PASS")

spark.stop()