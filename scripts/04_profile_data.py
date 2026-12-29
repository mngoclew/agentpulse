import pyarrow.dataset as ds
import pandas as pd

dataset = ds.dataset(
    "data/raw/data/train",
    format="parquet"
)

# Select only session-level columns
columns = [
    "session_id", "run_id", "harness",
    "benchmark", "score", "success",
    "status", "steps", "agent_cost",
    "execution_time", "total_tokens"
]

df = dataset.to_table(columns=columns).to_pandas()

# Dataset overview
print("\nDataset shape:")
print(df.shape)

# Missing values
print("\nMissing values:")
print(df.isna().sum())

# Duplicate session IDs
print("\nDuplicate session IDs:")
print(df.duplicated(subset=["session_id"]).sum())

# Status distribution
print("\nStatus distribution:")
print(df["status"].value_counts(dropna=False))

# Benchmark distribution
print("\nBenchmark distribution:")
print(df["benchmark"].value_counts())

# Numeric statistics
print("\nNumeric statistics:")
print(df.describe())