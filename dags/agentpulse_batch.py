from datetime import datetime, timedelta, timezone
from pathlib import Path
from shlex import quote

from airflow.sdk import DAG
from airflow.providers.standard.operators.bash import BashOperator

# Project configuration
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON = PROJECT_ROOT / ".venv312" / "bin" / "python"

# Task configuration
default_args = {
    "owner": "agentpulse",
    "retries": 1,
    "retry_delay": timedelta(minutes=2)
}

# Define the batch DAG
with DAG(
    dag_id="agentpulse_batch_pipeline",
    description="AgentPulse Silver-to-Gold batch pipeline",
    default_args=default_args,
    start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    max_active_tasks=1,
    tags=["agentpulse", "batch", "pyspark", "delta"]
) as dag:

    def run_script(task_id, filename):
        return BashOperator(
            task_id=task_id,
            bash_command=(
                f"export PYSPARK_PYTHON={quote(str(PYTHON))}; "
                f"exec {quote(str(PYTHON))} -u scripts/{filename}"
            ),
            cwd=str(PROJECT_ROOT),
            do_xcom_push=False,
            skip_on_exit_code=None
        )

    # Silver layer
    silver_sessions = run_script(
        "silver_sessions", "06_silver_sessions.py"
    )

    silver_spans = run_script(
        "silver_spans", "07_silver_spans.py"
    )

    validate_silver = run_script(
        "validate_silver", "08_validate_silver.py"
    )

    # Gold dimensional modeling
    gold_dimensions = run_script(
        "gold_dimensions", "09_gold_dimensions.py"
    )

    gold_facts = run_script(
        "gold_facts", "10_gold_facts.py"
    )

    # Gold analytics marts
    gold_benchmark = run_script(
        "gold_benchmark", "11_gold_benchmark.py"
    )

    gold_model = run_script(
        "gold_model", "12_gold_model.py"
    )

    gold_harness = run_script(
        "gold_harness", "13_gold_harness.py"
    )

    gold_daily_reliability = run_script(
        "gold_daily_reliability",
        "14_gold_daily_reliability.py"
    )
    
    validate_batch = run_script(
        "validate_batch",
        "22_validate_batch.py"
    )

    # Task dependencies
    (
        silver_sessions
        >> silver_spans
        >> validate_silver
        >> gold_dimensions
        >> gold_facts
        >> gold_benchmark
        >> gold_model
        >> gold_harness
        >> gold_daily_reliability
        >> validate_batch
    )