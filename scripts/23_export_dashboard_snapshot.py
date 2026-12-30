from pathlib import Path

import pyarrow.parquet as pq
from deltalake import DeltaTable


ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "data/dashboard_snapshot"
OUTPUT.mkdir(parents=True, exist_ok=True)

TABLES = {
    "agg_benchmark_performance": (
        "data/gold/agg_benchmark_performance",
        [
            "benchmark",
            "total_sessions",
            "successful_sessions",
            "failed_sessions",
            "success_rate_pct",
            "total_tokens",
            "total_spans"
        ]
    ),

    "agg_model_performance": (
        "data/gold/agg_model_performance",
        [
            "model",
            "associated_sessions",
            "observed_sessions",
            "model_tagged_spans",
            "associated_success_rate_pct",
            "avg_span_duration_ms",
            "p95_span_duration_ms"
        ]
    ),

    "agg_harness_performance": (
        "data/gold/agg_harness_performance",
        [
            "benchmark",
            "harness",
            "total_sessions",
            "successful_sessions",
            "failed_sessions",
            "success_rate_pct",
            "avg_score",
            "cost_per_success"
        ]
    ),

    "agg_daily_reliability": (
        "data/gold/agg_daily_reliability",
        [
            "date_value",
            "total_sessions",
            "known_outcomes",
            "successful_sessions",
            "failed_sessions",
            "success_rate_pct",
            "rolling_7d_success_rate_pct",
            "total_tokens"
        ]
    ),

    "agg_minute_metrics": (
        "data/streaming/gold/agg_minute_metrics",
        [
            "window_start",
            "window_end",
            "total_spans",
            "error_spans",
            "error_rate_pct",
            "avg_duration_ms",
            "max_duration_ms",
            "total_input_tokens",
            "total_output_tokens"
        ]
    )
}


for name, (source, columns) in TABLES.items():

    dataset = DeltaTable(
        str(ROOT / source)
    ).to_pyarrow_dataset()

    table = dataset.to_table(columns=columns)

    destination = OUTPUT / f"{name}.parquet"

    pq.write_table(
        table,
        destination,
        compression="snappy"
    )

    print(f"[PASS] {name}: {table.num_rows} rows")


print("\nDashboard snapshots exported successfully.")