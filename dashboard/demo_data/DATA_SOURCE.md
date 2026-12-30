# Data Source and Provenance

## Original Dataset

- Provider: Exgentic
- Dataset: Exgentic/traces-v2
- Source: https://huggingface.co/datasets/Exgentic/traces-v2
- License: CDLA-Permissive-2.0

## Public Demo

The dashboard uses aggregated snapshots generated
by the AgentPulse data engineering pipeline.

- 10,573 historical agent sessions
- 626,278 historical spans
- 8 AI models
- 6 benchmarks
- 2,000 replayed streaming events

Monitoring metrics are derived from controlled
Airflow success, retry, and failure tests.

The public demo does not run live Kafka, Spark,
or Airflow services.

Raw traces, individual monitoring logs, and
credentials are excluded from this repository.