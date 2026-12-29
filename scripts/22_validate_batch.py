from pathlib import Path
from deltalake import DeltaTable

ROOT = Path(__file__).resolve().parents[1]


# Read Delta tables
def read_table(path):
    return DeltaTable(str(ROOT / path)).to_pyarrow_dataset()


def count_rows(path):
    return read_table(path).count_rows()


def sum_column(path, column):
    table = read_table(path).to_table(columns=[column])
    return sum(table[column].to_pylist())


# Validation helper
failures = []


def check(name, actual, expected):
    passed = actual == expected
    status = "PASS" if passed else "FAIL"

    print(f"[{status}] {name}")
    print(f"  Actual: {actual}")
    print(f"  Expected: {expected}")

    if not passed:
        failures.append(name)


# 1. Silver-to-Gold reconciliation
silver_sessions = count_rows("data/silver/sessions")
silver_spans = count_rows("data/silver/spans")

gold_sessions = count_rows("data/gold/fact_sessions")
gold_spans = count_rows("data/gold/fact_spans")

check("Session reconciliation", gold_sessions, silver_sessions)
check("Span reconciliation", gold_spans, silver_spans)


# 2. Benchmark mart reconciliation
check(
    "Benchmark sessions",
    sum_column(
        "data/gold/agg_benchmark_performance",
        "total_sessions"
    ),
    gold_sessions
)

check(
    "Benchmark spans",
    sum_column(
        "data/gold/agg_benchmark_performance",
        "total_spans"
    ),
    gold_spans
)


# 3. Model mart reconciliation
check(
    "Model relationships",
    sum_column(
        "data/gold/agg_model_performance",
        "associated_sessions"
    ),
    count_rows("data/gold/bridge_session_model")
)


# 4. Harness mart reconciliation
check(
    "Harness sessions",
    sum_column(
        "data/gold/agg_harness_performance",
        "total_sessions"
    ),
    gold_sessions
)


# 5. Daily reliability reconciliation
check(
    "Daily reliability sessions",
    sum_column(
        "data/gold/agg_daily_reliability",
        "total_sessions"
    ),
    gold_sessions
)


# Final quality gate
import os
import sys

print("\nDATA QUALITY SUMMARY")
print("Failed checks:", len(failures))

if failures:
    print("Batch data quality gate: FAIL")
    print("Failed rules:", ", ".join(failures))
    exit_code = 1
else:
    print("Batch data quality gate: PASS")
    exit_code = 0

sys.stdout.flush()
sys.stderr.flush()

os._exit(exit_code)