import argparse
import json
import time

from datetime import datetime, timezone
from itertools import islice
from confluent_kafka import Producer
from deltalake import DeltaTable


TOPIC = "agentpulse.spans.v1"
SOURCE = "data/silver/spans"

# Configure replay parameters
parser = argparse.ArgumentParser()
parser.add_argument("--limit", type=int, default=1000)
parser.add_argument("--rate", type=int, default=100)
args = parser.parse_args()

if args.limit < 0 or args.rate < 0:
    parser.error("Limit and rate must be non-negative.")

# Configure Kafka producer
producer = Producer({
    "bootstrap.servers": "localhost:9092",
    "enable.idempotence": True,
    "acks": "all",
    "compression.type": "lz4",
    "linger.ms": 20,
    "queue.buffering.max.messages": 10000,
    "message.timeout.ms": 30000
})

stats = {
    "sent": 0,
    "delivered": 0,
    "failed": 0
}


# Track delivery results
def delivery_report(err, msg):
    if err is not None:
        stats["failed"] += 1
        print("Delivery failed:", err)
    else:
        stats["delivered"] += 1


# Convert timestamps to UTC strings
def to_utc(value):
    if value is None:
        return None

    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)

    return value.astimezone(timezone.utc).isoformat()


# Read Delta table in small batches
def iter_spans():
    dataset = DeltaTable(SOURCE).to_pyarrow_dataset()

    for batch in dataset.to_batches(batch_size=1000):
        yield from batch.to_pylist()


rows = iter_spans()

if args.limit > 0:
    rows = islice(rows, args.limit)


# Replay historical spans
for row in rows:

    event = dict(row)

    event["event_id"] = (
        f"{row['trace_id']}:{row['span_id']}"
    )

    event["schema_version"] = 1
    event["start_time"] = to_utc(row["start_time"])
    event["end_time"] = to_utc(row["end_time"])

    event["replayed_at"] = datetime.now(
        timezone.utc
    ).isoformat()

    payload = json.dumps(
        event, allow_nan=False
    ).encode("utf-8")

    # Publish event to Kafka
    while True:
        try:
            producer.produce(
                topic=TOPIC,
                key=str(row["session_id"]),
                value=payload,
                on_delivery=delivery_report
            )
            break

        except BufferError:
            producer.poll(0.2)

    stats["sent"] += 1

    producer.poll(0)

    if args.rate > 0:
        time.sleep(1 / args.rate)

    if stats["sent"] % 1000 == 0:
        print("Events queued:", stats["sent"])


# Wait for pending messages
pending = producer.flush(60)

# Validate delivery
print("\nKAFKA PRODUCER SUMMARY")
print("Events sent:", stats["sent"])
print("Events delivered:", stats["delivered"])
print("Failed events:", stats["failed"])
print("Pending events:", pending)

if (
    stats["sent"] != stats["delivered"]
    or stats["failed"] > 0
    or pending > 0
):
    raise RuntimeError("Producer validation failed.")

print("Producer validation: PASS")