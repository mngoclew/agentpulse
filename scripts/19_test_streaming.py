import argparse
import json

from collections import Counter
from itertools import islice
from confluent_kafka import Producer
from deltalake import DeltaTable


TOPIC = "agentpulse.spans.v1"

BRONZE = "data/streaming/bronze/spans"
SILVER = "data/streaming/silver/spans"
QUARANTINE = "data/streaming/quarantine/spans"


# 1. Read Delta tables

def dataset(path):
    return DeltaTable(path).to_pyarrow_dataset()


def get_counts():
    return {
        "bronze": dataset(BRONZE).count_rows(),
        "silver": dataset(SILVER).count_rows(),
        "quarantine": dataset(QUARANTINE).count_rows()
    }


# 2. Inject duplicate and invalid events

def inject_events():

    baseline = get_counts()

    if baseline != {
        "bronze": 1000,
        "silver": 1000,
        "quarantine": 0
    }:
        raise RuntimeError(
            f"Unexpected baseline: {baseline}"
        )

    producer = Producer({
        "bootstrap.servers": "127.0.0.1:9092",
        "broker.address.family": "v4",
        "enable.idempotence": True,
        "acks": "all"
    })

    # Read original messages from Bronze

    rows = (
        row
        for batch in dataset(BRONZE).to_batches(
            columns=["kafka_key", "raw_json"],
            batch_size=1000
        )
        for row in batch.to_pylist()
    )

    samples = list(islice(rows, 5))

    # Create 5 duplicate events

    messages = [
        (row["kafka_key"], row["raw_json"])
        for row in samples
    ]

    base = json.loads(samples[0]["raw_json"])
    key = samples[0]["kafka_key"]

    # Invalid case 1: negative duration

    invalid_duration = {
        **base,
        "duration_ms": -100,
        "test_case": "negative_duration"
    }

    # Invalid case 2: missing event ID

    missing_id = {
        **base,
        "event_id": None,
        "test_case": "missing_identifier"
    }

    # Invalid case 3: unsupported schema version

    invalid_version = {
        **base,
        "schema_version": 999,
        "test_case": "invalid_schema_version"
    }

    # Invalid case 4: malformed JSON

    malformed_json = '{"test_case":"malformed_json",'

    messages.extend([
        (key, json.dumps(invalid_duration)),
        (key, json.dumps(missing_id)),
        (key, json.dumps(invalid_version)),
        (key, malformed_json)
    ])

    # Publish test events

    stats = {
        "delivered": 0,
        "failed": 0
    }

    def delivery_report(err, msg):
        if err is not None:
            stats["failed"] += 1
            print("Delivery error:", err)
        else:
            stats["delivered"] += 1

    for key, payload in messages:

        producer.produce(
            topic=TOPIC,
            key=key,
            value=payload,
            on_delivery=delivery_report
        )

        producer.poll(0)

    pending = producer.flush(60)

    print("\nTEST EVENT INJECTION")
    print("Duplicate events sent: 5")
    print("Invalid events sent: 4")
    print("Events delivered:", stats["delivered"])
    print("Failed events:", stats["failed"])

    if (
        stats["delivered"] != 9
        or stats["failed"] > 0
        or pending > 0
    ):
        raise RuntimeError("Test injection failed.")

    print("Test injection: PASS")


# 3. Verify pipeline reliability

def verify_results():

    counts = get_counts()

    reasons = Counter(
        dataset(QUARANTINE)
        .to_table(columns=["dq_error"])
        .column("dq_error")
        .to_pylist()
    )

    duplicates = (
        counts["bronze"]
        - counts["silver"]
        - counts["quarantine"]
    )

    print("\nSTREAMING RELIABILITY TEST")
    print("Bronze records:", counts["bronze"])
    print("Silver records:", counts["silver"])
    print("Quarantined records:", counts["quarantine"])
    print("Duplicate events excluded:", duplicates)

    print("\nQUARANTINE REASONS")

    for reason, count in sorted(reasons.items()):
        print(reason, ":", count)

    expected_reasons = {
        "INVALID_DURATION": 1,
        "MISSING_IDENTIFIER": 1,
        "INVALID_SCHEMA_VERSION": 1,
        "INVALID_JSON": 1
    }

    if (
        counts["bronze"] != 1009
        or counts["silver"] != 1000
        or counts["quarantine"] != 4
        or duplicates != 5
        or reasons != expected_reasons
    ):
        raise RuntimeError("Reliability test failed.")

    print("\nStreaming reliability test: PASS")


# 4. Command-line interface

parser = argparse.ArgumentParser()

parser.add_argument(
    "mode",
    choices=["inject", "verify"]
)

args = parser.parse_args()

if args.mode == "inject":
    inject_events()
else:
    verify_results()