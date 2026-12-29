from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T
from delta import configure_spark_with_delta_pip

# Initialize Spark with Delta Lake
builder = SparkSession.builder \
    .appName("AgentPulse-Silver-Spans") \
    .master("local[1]") \
    .config("spark.sql.extensions",
            "io.delta.sql.DeltaSparkSessionExtension") \
    .config("spark.sql.catalog.spark_catalog",
            "org.apache.spark.sql.delta.catalog.DeltaCatalog") \
    .config("spark.sql.session.timeZone", "UTC") \
    .config("spark.sql.shuffle.partitions", "8") \
    .config("spark.sql.parquet.columnarReaderBatchSize", "1") \
    .config("spark.sql.parquet.enableNestedColumnVectorizedReader", "false")

spark = configure_spark_with_delta_pip(builder).getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

# Define source path
raw_path = "data/raw/data/train"

# Extract original schema
source_schema = spark.read.parquet(raw_path).schema
span_type = source_schema["spans"].dataType.elementType
attr_type = span_type["attributes"].dataType

# Select required span fields
span_fields = [
    "trace_id", "span_id", "parent_span_id",
    "name", "kind", "start_time", "end_time"
]

attr_fields = [
    "gen_ai.operation.name",
    "gen_ai.request.model",
    "gen_ai.usage.input_tokens",
    "gen_ai.usage.output_tokens",
    "exgentic.actor.role"
]

# Schema pruning
span_schema = T.StructType(
    [span_type[name] for name in span_fields] + [
        T.StructField(
            "status",
            T.StructType([
                span_type["status"].dataType["code"]
            ]),
            True
        ),
        T.StructField(
            "attributes",
            T.StructType([
                attr_type[name] for name in attr_fields
            ]),
            True
        )
    ]
)

read_schema = T.StructType([
    source_schema["session_id"],
    T.StructField("spans", T.ArrayType(span_schema), True)
])

# Read only required fields
df = spark.read.schema(read_schema).parquet(raw_path)

# Flatten nested spans
exploded = df.select(
    "session_id",
    F.posexplode("spans").alias("span_index", "span")
)

# Extract and standardize span fields
spans = exploded.select(
    "session_id",
    "span_index",
    F.col("span.trace_id").alias("trace_id"),
    F.col("span.span_id").alias("span_id"),
    F.col("span.parent_span_id").alias("parent_span_id"),
    F.col("span.name").alias("span_name"),
    F.col("span.kind").alias("span_kind"),
    F.try_to_timestamp("span.start_time").alias("start_time"),
    F.try_to_timestamp("span.end_time").alias("end_time"),
    F.col("span.status.code").alias("status_code"),
    F.col("span.attributes.`gen_ai.operation.name`").alias("operation"),
    F.col("span.attributes.`gen_ai.request.model`").alias("model"),
    F.col("span.attributes.`gen_ai.usage.input_tokens`").alias("input_tokens"),
    F.col("span.attributes.`gen_ai.usage.output_tokens`").alias("output_tokens"),
    F.col("span.attributes.`exgentic.actor.role`").alias("actor_role")
)

# Calculate duration in milliseconds
spans = spans.withColumn(
    "duration_ms",
    (
        F.unix_micros("end_time") -
        F.unix_micros("start_time")
    ) / 1000
)

# Write Silver table
spans.write \
    .format("delta") \
    .mode("overwrite") \
    .save("data/silver/spans")

# Validate output
result = spark.read.format("delta").load(
    "data/silver/spans"
)

result.agg(
    F.count("*").alias("total_spans"),
    F.countDistinct("trace_id", "span_id").alias("unique_spans")
).show()

spark.stop()