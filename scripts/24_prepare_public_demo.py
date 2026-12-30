import json
import shutil
from pathlib import Path
from collections import Counter
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "data" / "dashboard_snapshot"
DESTINATION = ROOT / "dashboard" / "demo_data"

TABLES = [
    "agg_benchmark_performance",
    "agg_model_performance",
    "agg_harness_performance",
    "agg_daily_reliability",
    "agg_minute_metrics"
]

# Validate exported snapshots
for name in TABLES:
    df = pd.read_parquet(SOURCE / f"{name}.parquet")

    if df.empty:
        raise ValueError(f"Empty snapshot: {name}")

    print(f"[PASS] {name}: {len(df)} rows")

# Reconcile batch metrics
benchmark = pd.read_parquet(
    SOURCE / "agg_benchmark_performance.parquet"
)

daily = pd.read_parquet(
    SOURCE / "agg_daily_reliability.parquet"
)

assert benchmark["total_sessions"].sum() == daily["total_sessions"].sum()

print("\n[PASS] Batch session reconciliation")

# Prepare a sanitized monitoring summary
monitoring_file = ROOT / "data/monitoring/airflow_events.jsonl"

event_types = [
    "TASK_SUCCESS",
    "TASK_RETRY",
    "TASK_FAILED",
    "PIPELINE_SUCCESS",
    "PIPELINE_FAILED"
]

counts = Counter()

with monitoring_file.open() as file:
    for line in file:
        event = json.loads(line)

        if event.get("dag_id") == "agentpulse_monitoring_test":
            event_type = event.get("event_type")

            if event_type in event_types:
                counts[event_type] += 1

# Copy approved aggregate snapshots
DESTINATION.mkdir(parents=True, exist_ok=True)

for name in TABLES:
    shutil.copyfile(
        SOURCE / f"{name}.parquet",
        DESTINATION / f"{name}.parquet"
    )

with (DESTINATION / "monitoring_summary.json").open("w") as file:
    json.dump(
        {name: counts[name] for name in event_types},
        file,
        indent=4
    )

print("\nMonitoring summary:")
print(dict(counts))

print("\nPublic demo data prepared successfully.")