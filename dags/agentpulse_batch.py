import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from shlex import quote

from airflow.sdk import DAG, Param
from airflow.providers.standard.operators.bash import BashOperator


# 1. Project configuration

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PYTHON = PROJECT_ROOT / ".venv312" / "bin" / "python"

MONITORING_FILE = (
    PROJECT_ROOT / "data" / "monitoring" / "airflow_events.jsonl"
)


# 2. Monitoring and alerting callbacks

def log_event(context, event_type, severity):

    ti = context.get("ti")
    error = context.get("exception")

    event = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event_type": event_type,
        "severity": severity,
        "dag_id": getattr(ti, "dag_id", None),
        "task_id": getattr(ti, "task_id", None),
        "run_id": context.get("run_id") or getattr(ti, "run_id", None),
        "try_number": getattr(ti, "try_number", None),
        "error_type": type(error).__name__ if error else None
    }

    MONITORING_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with MONITORING_FILE.open("a", encoding="utf-8") as file:
        file.write(json.dumps(event) + "\n")

    print(f"[MONITORING] {json.dumps(event)}")


def task_success(context):
    log_event(context, "TASK_SUCCESS", "INFO")


def task_retry(context):
    log_event(context, "TASK_RETRY", "WARNING")


def task_failure(context):
    log_event(context, "TASK_FAILED", "ERROR")


def pipeline_success(context):
    log_event(context, "PIPELINE_SUCCESS", "INFO")


def pipeline_failure(context):
    log_event(context, "PIPELINE_FAILED", "ERROR")


# 3. Default task configuration

default_args = {
    "owner": "agentpulse",
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
    "on_success_callback": task_success,
    "on_retry_callback": task_retry,
    "on_failure_callback": task_failure
}


# 4. Main batch pipeline

with DAG(
    dag_id="agentpulse_batch_pipeline",
    description="AgentPulse Silver-to-Gold batch pipeline",
    default_args=default_args,
    start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    max_active_tasks=1,
    on_success_callback=pipeline_success,
    on_failure_callback=pipeline_failure,
    tags=["agentpulse", "batch", "pyspark", "delta"]
) as dag:

    def run_script(task_id, filename, **kwargs):

        return BashOperator(
            task_id=task_id,
            bash_command=(
                f"export PYSPARK_PYTHON={quote(str(PYTHON))}; "
                f"exec {quote(str(PYTHON))} -u scripts/{filename}"
            ),
            cwd=str(PROJECT_ROOT),
            do_xcom_push=False,
            skip_on_exit_code=None,
            **kwargs
        )

    silver_sessions = run_script(
        "silver_sessions", "06_silver_sessions.py"
    )

    silver_spans = run_script(
        "silver_spans", "07_silver_spans.py"
    )

    validate_silver = run_script(
        "validate_silver", "08_validate_silver.py"
    )

    gold_dimensions = run_script(
        "gold_dimensions", "09_gold_dimensions.py"
    )

    gold_facts = run_script(
        "gold_facts", "10_gold_facts.py"
    )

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
        "22_validate_batch.py",
        execution_timeout=timedelta(minutes=2)
    )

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


# 5. Monitoring test pipeline

with DAG(
    dag_id="agentpulse_monitoring_test",
    description="Test pipeline monitoring and failure alerting",
    default_args=default_args,
    start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    params={
        "simulate_failure": Param(True, type="boolean")
    },
    on_success_callback=pipeline_success,
    on_failure_callback=pipeline_failure,
    tags=["agentpulse", "testing", "monitoring"]
) as monitoring_test:

    success_test = BashOperator(
        task_id="test_success",
        bash_command="echo 'Monitoring success test'"
    )

    failure_test = BashOperator(
        task_id="test_failure",
        bash_command=(
            "echo 'Monitoring outcome test'; "
            "exit {{ 1 if params.simulate_failure else 0 }}"
        ),
        retries=1,
        retry_delay=timedelta(seconds=5)
    )

    success_test >> failure_test