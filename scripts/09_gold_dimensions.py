from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from delta import configure_spark_with_delta_pip

# Initialize Spark
builder = SparkSession.builder \
    .appName("AgentPulse-Gold-Dimensions") \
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

# Reusable dimension function
def create_dimension(df, column, key):

    return df.select(column) \
        .filter(
            F.col(column).isNotNull() &
            (F.length(F.trim(F.col(column))) > 0)
        ) \
        .distinct() \
        .withColumn(
            key,
            F.sha2(F.col(column), 256)
        ) \
        .select(key, column)

# 1. Benchmark dimension
dim_benchmark = create_dimension(
    sessions,
    "benchmark",
    "benchmark_key"
)

# 2. Harness dimension
dim_harness = create_dimension(
    sessions,
    "harness",
    "harness_key"
)

# 3. Model dimension
session_models = sessions.select(
    F.explode("models").alias("model")
)

span_models = spans.select("model")

all_models = session_models.unionByName(span_models)

dim_model = create_dimension(
    all_models,
    "model",
    "model_key"
)

# 4. Date dimension
session_dates = sessions.select(
    F.to_date("collected_at_utc").alias("date_value")
)

span_dates = spans.select(
    F.to_date("start_time").alias("date_value")
)

all_dates = session_dates.unionByName(span_dates)

date_range = all_dates.agg(
    F.min("date_value").alias("min_date"),
    F.max("date_value").alias("max_date")
)

dim_date = date_range.select(
    F.explode(
        F.sequence("min_date", "max_date")
    ).alias("date_value")
).withColumn(
    "date_key",
    F.date_format("date_value", "yyyyMMdd").cast("int")
).withColumn(
    "year", F.year("date_value")
).withColumn(
    "quarter", F.quarter("date_value")
).withColumn(
    "month", F.month("date_value")
).withColumn(
    "day", F.dayofmonth("date_value")
).withColumn(
    "day_of_week", F.dayofweek("date_value")
).select(
    "date_key",
    "date_value",
    "year",
    "quarter",
    "month",
    "day",
    "day_of_week"
)

# Write all Gold dimensions
dimensions = {
    "dim_benchmark": dim_benchmark,
    "dim_harness": dim_harness,
    "dim_model": dim_model,
    "dim_date": dim_date
}

for name, df in dimensions.items():

    path = f"data/gold/{name}"

    df.write \
        .format("delta") \
        .mode("overwrite") \
        .save(path)

    print(f"{name}: {df.count()} rows")

    df.show(5)

spark.stop()