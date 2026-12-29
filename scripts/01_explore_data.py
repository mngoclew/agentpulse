from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq

# Download one Parquet shard
path = hf_hub_download(
    repo_id="Exgentic/traces-v2",
    filename="data/train/0000.parquet",
    repo_type="dataset",
    local_dir="data/raw"
)

# Inspect the Parquet file
file = pq.ParquetFile(path)

print("Number of rows:", file.metadata.num_rows)
print("Columns:", file.schema_arrow.names)

print("\nSchema:")
print(file.schema_arrow)