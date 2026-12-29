import pyarrow.parquet as pq

file = pq.ParquetFile("data/raw/data/train/0000.parquet")

batch = next(file.iter_batches(batch_size=1))
session = batch.to_pylist()[0]

for key, value in session.items():
    if key != "spans":
        print(f"{key}: {value}")

span = session["spans"][0]

for key, value in span.items():
    if key not in ["attributes", "resource_attributes", "events"]:
        print(f"{key}: {value}")