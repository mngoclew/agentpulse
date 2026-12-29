import json
import unittest

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from dags import agentpulse_batch as pipeline


class TestBatchPipeline(unittest.TestCase):

    def test_task_count(self):

        self.assertEqual(len(pipeline.dag.tasks), 10)

    def test_task_dependencies(self):

        expected_order = [
            "silver_sessions",
            "silver_spans",
            "validate_silver",
            "gold_dimensions",
            "gold_facts",
            "gold_benchmark",
            "gold_model",
            "gold_harness",
            "gold_daily_reliability",
            "validate_batch"
        ]

        self.assertEqual(
            set(pipeline.dag.task_ids),
            set(expected_order)
        )

        for current, downstream in zip(
            expected_order,
            expected_order[1:]
        ):

            task = pipeline.dag.get_task(current)

            self.assertEqual(
                task.downstream_task_ids,
                {downstream}
            )

        final_task = pipeline.dag.get_task("validate_batch")

        self.assertEqual(final_task.downstream_task_ids, set())

    def test_retry_configuration(self):

        task = pipeline.dag.get_task("validate_batch")

        self.assertEqual(task.retries, 1)

    def test_quality_gate_timeout(self):

        task = pipeline.dag.get_task("validate_batch")

        self.assertEqual(
            task.execution_timeout.total_seconds(),
            120
        )


class TestMonitoring(unittest.TestCase):

    def test_monitoring_events(self):

        with TemporaryDirectory() as temp_dir:

            log_path = Path(temp_dir) / "events.jsonl"

            context = {
                "ti": SimpleNamespace(
                    dag_id="test_dag",
                    task_id="test_task",
                    try_number=1
                ),
                "run_id": "test_run"
            }

            with patch.object(
                pipeline,
                "MONITORING_FILE",
                log_path
            ):

                pipeline.task_success(context)
                pipeline.task_retry(context)
                pipeline.task_failure(context)
                pipeline.pipeline_success(context)
                pipeline.pipeline_failure(context)

            events = [
                json.loads(line)
                for line in log_path.read_text().splitlines()
            ]

            self.assertEqual(len(events), 5)

            self.assertEqual(
                [event["event_type"] for event in events],
                [
                    "TASK_SUCCESS",
                    "TASK_RETRY",
                    "TASK_FAILED",
                    "PIPELINE_SUCCESS",
                    "PIPELINE_FAILED"
                ]
            )

            self.assertEqual(
                [event["severity"] for event in events],
                [
                    "INFO",
                    "WARNING",
                    "ERROR",
                    "INFO",
                    "ERROR"
                ]
            )

            for event in events:
                self.assertEqual(
                    event["run_id"],
                    "test_run"
                )


if __name__ == "__main__":
    unittest.main()