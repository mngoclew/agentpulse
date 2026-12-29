from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from delta import configure_spark_with_delta_pip

# Initialize Spark
builder = SparkSession.builder \
    .appName("AgentPulse-Data-Quality") \
    .master("local[2]") \
    .config("spark.sql.extensions",
            "io.delta.sql.DeltaSparkSessionExtension") \
    .config("spark.sql.catalog.spark_catalog",
            "org.apache.spark.sql.delta.catalog.DeltaCatalog") \
    .config("spark.sql.session.timeZone", "UTC")

spark = configure_spark_with_delta_pip(builder).getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

# Read Silver tables
sessions = spark.read.format("delta").load(
    "data/silver/sessions"
)

spans = spark.read.format("delta").load(
    "data/silver/spans"
)

# Store validation results
checks = []

def check(name, actual, expected):
    passed = actual == expected

    checks.append(passed)

    status = "PASS" if passed else "FAIL"

    print(
        f"[{status}] {name}: "
        f"actual={actual}, expected={expected}"
    )

# 1. Session validation
session_count = sessions.count()

check(
    "Session row count",
    session_count,
    10573
)

check(
    "Session key uniqueness",
    sessions.select("session_id").distinct().count(),
    session_count
)

check(
    "Null session IDs",
    sessions.filter(F.col("session_id").isNull()).count(),
    0
)

check(
    "Null collection timestamps",
    sessions.filter(F.col("collected_at_utc").isNull()).count(),
    0
)

# 2. Span validation
span_count = spans.count()

check(
    "Span row count",
    span_count,
    626278
)

check(
    "Span composite key uniqueness",
    spans.select("trace_id", "span_id").distinct().count(),
    span_count
)

check(
    "Null span keys",
    spans.filter(
        F.col("trace_id").isNull() |
        F.col("span_id").isNull()
    ).count(),
    0
)

# 3. Referential integrity
orphan_spans = spans.join(
    sessions.select("session_id"),
    on="session_id",
    how="left_anti"
)

check(
    "Orphan spans",
    orphan_spans.count(),
    0
)

# 4. Timestamp and duration validation
check(
    "Missing span timestamps",
    spans.filter(
        F.col("start_time").isNull() |
        F.col("end_time").isNull()
    ).count(),
    0
)

check(
    "Negative durations",
    spans.filter(F.col("duration_ms") < 0).count(),
    0
)

# 5. Token validation
check(
    "Negative input tokens",
    spans.filter(F.col("input_tokens") < 0).count(),
    0
)

check(
    "Negative output tokens",
    spans.filter(F.col("output_tokens") < 0).count(),
    0
)

# Final validation result
print("\nDATA QUALITY SUMMARY")
print(f"Passed checks: {sum(checks)}/{len(checks)}")

spark.stop()

if not all(checks):
    raise RuntimeError("Silver data quality validation failed.")

print("All data quality checks passed.")