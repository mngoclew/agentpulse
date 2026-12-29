from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from delta import configure_spark_with_delta_pip

# Initialize Spark
builder = SparkSession.builder \
    .appName("AgentPulse-Daily-Reliability") \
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
dim_date = read_gold("dim_date")

# 1. Find earliest observed span per session
first_span = spans.groupBy("session_id").agg(
    F.min("start_time").alias("first_span_time")
)

dated_sessions = sessions.join(
    first_span,
    "session_id",
    "left"
).withColumn(
    "date_key",
    F.date_format("first_span_time", "yyyyMMdd").cast("int")
)

# Count sessions without observed execution date
missing_start = dated_sessions.filter(
    F.col("date_key").isNull()
).count()

# 2. Aggregate daily metrics
daily_metrics = dated_sessions.filter(
    F.col("date_key").isNotNull()
).groupBy("date_key").agg(

    F.count("*").alias("total_sessions"),

    F.count("success").alias("known_outcomes"),

    F.count(F.when(F.col("success") == True, 1))
        .alias("successful_sessions"),

    F.count(F.when(F.col("success") == False, 1))
        .alias("failed_sessions"),

    F.avg("execution_time").alias("avg_execution_time"),

    F.percentile_approx("execution_time", 0.95)
        .alias("p95_execution_time"),

    F.sum("agent_cost").alias("total_agent_cost"),

    F.sum("total_tokens").alias("total_tokens")
)

# 3. Include dates without sessions
daily = dim_date.select(
    "date_key",
    "date_value"
).join(
    daily_metrics,
    "date_key",
    "left"
).fillna(0, subset=[
    "total_sessions",
    "known_outcomes",
    "successful_sessions",
    "failed_sessions"
])

# 4. Calculate daily success rate
daily = daily.withColumn(
    "success_rate_pct",
    F.when(
        F.col("known_outcomes") > 0,
        F.col("successful_sessions") /
        F.col("known_outcomes") * 100
    )
)

# 5. Calculate 7-day rolling success rate
window_7d = Window.orderBy("date_key").rowsBetween(-6, 0)

daily = daily.withColumn(
    "rolling_7d_successes",
    F.sum("successful_sessions").over(window_7d)
).withColumn(
    "rolling_7d_outcomes",
    F.sum("known_outcomes").over(window_7d)
).withColumn(
    "rolling_7d_success_rate_pct",
    F.when(
        F.col("rolling_7d_outcomes") > 0,
        F.col("rolling_7d_successes") /
        F.col("rolling_7d_outcomes") * 100
    )
)

# 6. Validate record counts
total = daily.agg(
    F.sum("total_sessions")
).first()[0]

if total + missing_start != sessions.count():
    raise RuntimeError("Daily reconciliation failed.")

# 7. Save Gold analytics mart
daily.write \
    .format("delta") \
    .mode("overwrite") \
    .save("data/gold/agg_daily_reliability")

# Display results
daily.filter(
    F.col("total_sessions") > 0
).select(
    "date_value",
    "total_sessions",
    "failed_sessions",
    F.round("success_rate_pct", 2).alias("success_rate_pct"),
    F.round("rolling_7d_success_rate_pct", 2)
        .alias("rolling_7d_success_rate")
).orderBy(
    F.col("date_value").desc()
).show(15, truncate=False)

print("Daily mart rows:", daily.count())
print("Sessions without observed start:", missing_start)
print("Daily reconciliation: PASS")

spark.stop()