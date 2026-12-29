from huggingface_hub import snapshot_download
from pathlib import Path
import pyarrow.parquet as pq

path = snapshot_download(
    repo_id="Exgentic/traces-v2",
    repo_type="dataset",
    allow_patterns=["data/train/*.parquet"],
    local_dir="data/raw"
)

files = list(Path(path).glob("data/train/*.parquet"))

total_rows = 0

for file in files:
    rows = pq.ParquetFile(file).metadata.num_rows
    total_rows += rows

    print(f"{file.name}: {rows} rows")

print("Total files:", len(files))
print("Total rows:", total_rows)