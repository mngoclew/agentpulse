from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from delta import configure_spark_with_delta_pip

# Initialize Spark
builder = SparkSession.builder \
    .appName("AgentPulse-Harness-Mart") \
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
dim_harness = read_gold("dim_harness")
dim_benchmark = read_gold("dim_benchmark")

# 1. Aggregate harness performance
harness_performance = sessions.groupBy(
    "harness_key",
    "benchmark_key"
).agg(

    F.count("*").alias("total_sessions"),

    F.count(F.when(F.col("success") == True, 1))
        .alias("successful_sessions"),

    F.count(F.when(F.col("success") == False, 1))
        .alias("failed_sessions"),

    (F.avg(F.col("success").cast("double")) * 100)
        .alias("success_rate_pct"),

    F.avg("score").alias("avg_score"),

    F.avg("steps").alias("avg_steps"),

    F.avg("execution_time").alias("avg_execution_time"),

    F.percentile_approx("execution_time", 0.95)
        .alias("p95_execution_time"),

    F.sum("agent_cost").alias("total_agent_cost"),

    F.avg("agent_cost").alias("avg_agent_cost"),

    F.sum("total_tokens").alias("total_tokens")
)

# 2. Calculate cost per successful session
harness_performance = harness_performance.withColumn(
    "cost_per_success",
    F.when(
        F.col("successful_sessions") > 0,
        F.col("total_agent_cost") /
        F.col("successful_sessions")
    )
)

# 3. Join dimension tables
harness_performance = harness_performance \
    .join(F.broadcast(dim_harness), "harness_key", "left") \
    .join(F.broadcast(dim_benchmark), "benchmark_key", "left")

# 4. Validate record counts
total = harness_performance.agg(
    F.sum("total_sessions")
).first()[0]

if total != sessions.count():
    raise RuntimeError("Harness reconciliation failed.")

# 5. Write Gold analytics mart
harness_performance.write \
    .format("delta") \
    .mode("overwrite") \
    .save("data/gold/agg_harness_performance")

# Display results
harness_performance.select(
    "harness",
    "benchmark",
    "total_sessions",
    F.round("success_rate_pct", 2).alias("success_rate_pct"),
    F.round("avg_agent_cost", 4).alias("avg_agent_cost"),
    F.round("cost_per_success", 4).alias("cost_per_success")
).orderBy(
    "benchmark",
    F.col("success_rate_pct").desc()
).show(30, truncate=False)

print("Harness mart rows:", harness_performance.count())
print("Harness reconciliation: PASS")

spark.stop()