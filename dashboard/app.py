import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from deltalake import DeltaTable


# 1. Configuration

ROOT = Path(__file__).resolve().parents[1]

GOLD = ROOT / "data/gold"
STREAM_GOLD = ROOT / "data/streaming/gold"
MONITORING = ROOT / "data/monitoring/airflow_events.jsonl"
DEMO = ROOT / "dashboard/demo_data"

st.set_page_config(
    page_title="AgentPulse Analytics",
    page_icon="📊",
    layout="wide"
)

COLORS = [
    "#9B4A31",
    "#63744A",
    "#6A526F",
    "#BE8A38",
    "#4C706D",
    "#A16C83"
]

px.defaults.color_discrete_sequence = COLORS
px.defaults.template = "plotly_white"


# 2. Helper functions

def read_data(path):
    if public_demo:
        snapshot = DEMO / f"{path.name}.parquet"

        if not snapshot.exists():
            st.warning(f"Snapshot unavailable: {path.name}")
            return pd.DataFrame()

        return pd.read_parquet(snapshot)

    if not (path / "_delta_log").exists():
        st.warning(f"Delta table unavailable: {path.name}")
        return pd.DataFrame()

    return DeltaTable(str(path)).to_pyarrow_dataset().to_table().to_pandas()


def percentage(numerator, denominator):
    return numerator / denominator * 100 if denominator else 0.0


def compact_number(value):
    if value >= 1_000_000_000:
        return f"{value / 1_000_000_000:.2f}B"
    if value >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"
    if value >= 1_000:
        return f"{value / 1_000:.2f}K"
    return f"{value:,.0f}"


def display_table(df, first=None):
    columns = [
        col for col in df.columns
        if not col.endswith("_key")
    ]

    first = [
        col for col in (first or [])
        if col in columns
    ]

    columns = first + [
        col for col in columns
        if col not in first
    ]

    st.dataframe(df[columns], hide_index=True)


def chart(fig):
    fig.update_layout(
        template="plotly_white",
        colorway=COLORS,
        height=400,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="Space Grotesk, Arial",
            color="#2C2425",
            size=13
        ),
        title_font=dict(
            family="Fraunces, Georgia",
            size=22,
            color="#2C2425"
        ),
        margin=dict(l=20, r=20, t=70, b=30),
        legend_title_text=""
    )

    fig.update_xaxes(
        showgrid=False,
        automargin=True
    )

    fig.update_yaxes(
        gridcolor="#E4DACE",
        automargin=True
    )

    st.plotly_chart(fig, theme=None)


def read_monitoring():
    events = []

    if MONITORING.exists():
        with MONITORING.open() as file:
            for line in file:
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

    return pd.DataFrame(events)


# 3. Navigation and data source

st.sidebar.title("AgentPulse")
st.sidebar.caption("AI Agent Observability Platform")

local_available = (
    GOLD / "agg_benchmark_performance" / "_delta_log"
).exists()

demo_available = (
    DEMO / "agg_benchmark_performance.parquet"
).exists()

modes = []

if local_available:
    modes.append("Local Mode")

if demo_available:
    modes.append("Public Demo")

if not modes:
    st.error("No dashboard data available.")
    st.stop()

mode = st.sidebar.radio(
    "Data Mode",
    modes
)

public_demo = mode == "Public Demo"

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Agent Performance",
        "Reliability Analytics",
        "Live Streaming",
        "Pipeline Monitoring"
    ]
)

st.sidebar.divider()

if public_demo:
    st.sidebar.caption("Source: Parquet snapshots")
    st.info(
        "Public Demo — historical data and replay results. "
        "Live infrastructure is not connected."
    )
else:
    st.sidebar.button("Refresh data")
    st.sidebar.caption("Source: Delta Lake and local logs")


# 4. Agent Performance

if page == "Agent Performance":

    st.title("Agent Performance")
    st.caption("Historical performance across AI agents")

    benchmark = read_data(
        GOLD / "agg_benchmark_performance"
    )

    model = read_data(
        GOLD / "agg_model_performance"
    )

    harness = read_data(
        GOLD / "agg_harness_performance"
    )

    if benchmark.empty or model.empty or harness.empty:
        st.stop()

    total_tokens = benchmark["total_tokens"].sum()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Sessions",
        f"{benchmark['total_sessions'].sum():,}"
    )

    c2.metric(
        "Total Spans",
        f"{benchmark['total_spans'].sum():,}"
    )

    c3.metric("AI Models", model["model"].nunique())

    c4.metric(
        "Total Tokens",
        compact_number(total_tokens),
        help=f"Exact total: {total_tokens:,}"
    )

    st.divider()

    tab1, tab2, tab3 = st.tabs(
        ["Benchmarks", "Models", "Harnesses"]
    )

    with tab1:

        left, right = st.columns(2)

        with left:
            chart(px.bar(
                benchmark,
                x="benchmark",
                y="total_sessions",
                color="benchmark",
                title="Sessions by Benchmark"
            ))

        with right:
            chart(px.bar(
                benchmark,
                x="benchmark",
                y="success_rate_pct",
                color="benchmark",
                title="Benchmark Success Rate (%)"
            ))

        display_table(benchmark, ["benchmark"])

    with tab2:

        chart(px.bar(
            model,
            x="model",
            y="associated_success_rate_pct",
            color="model",
            title="Associated Session Success Rate (%)"
        ))

        st.caption(
            "Model associations can overlap. "
            "These metrics do not establish causal performance."
        )

        left, right = st.columns(2)

        with left:
            chart(px.bar(
                model,
                x="model",
                y="model_tagged_spans",
                title="Model-tagged Spans"
            ))

        with right:
            chart(px.bar(
                model,
                x="model",
                y="p95_span_duration_ms",
                title="P95 Span Duration (ms)"
            ))

        display_table(model, ["model"])

    with tab3:

        options = sorted(
            harness["benchmark"].dropna().unique()
        )

        selected = st.multiselect(
            "Select benchmarks",
            options,
            default=options
        )

        filtered = harness[
            harness["benchmark"].isin(selected)
        ]

        chart(px.bar(
            filtered,
            x="harness",
            y="success_rate_pct",
            color="benchmark",
            barmode="group",
            title="Harness Success Rate (%)"
        ))

        display_table(
            filtered,
            ["benchmark", "harness"]
        )


# 5. Reliability Analytics

elif page == "Reliability Analytics":

    st.title("Reliability Analytics")
    st.caption("Historical reliability and outcome trends")

    daily = read_data(
        GOLD / "agg_daily_reliability"
    )

    if daily.empty:
        st.stop()

    daily["date_value"] = pd.to_datetime(
        daily["date_value"]
    )

    daily = daily.sort_values("date_value")

    successful = daily["successful_sessions"].sum()
    failed = daily["failed_sessions"].sum()
    known = daily["known_outcomes"].sum()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Success Rate",
        f"{percentage(successful, known):.2f}%"
    )

    c2.metric("Successful", f"{successful:,}")
    c3.metric("Failed", f"{failed:,}")
    c4.metric("Known Outcomes", f"{known:,}")

    chart(px.line(
        daily,
        x="date_value",
        y=[
            "success_rate_pct",
            "rolling_7d_success_rate_pct"
        ],
        title="Daily and Rolling 7-Day Success Rate"
    ))

    chart(px.bar(
        daily,
        x="date_value",
        y=["successful_sessions", "failed_sessions"],
        title="Daily Session Outcomes",
        color_discrete_sequence=[
            "#63744A",
            "#9B4A31"
        ]
    ))

    chart(px.line(
        daily,
        x="date_value",
        y="total_tokens",
        title="Daily Token Usage"
    ))

    display_table(daily, ["date_value"])


# 6. Streaming Analytics

elif page == "Live Streaming":

    st.title(
        "Streaming Replay" if public_demo
        else "Live Streaming"
    )

    st.caption(
        "Kafka and Spark Structured Streaming metrics"
    )

    auto_refresh = False

    if not public_demo:
        auto_refresh = st.toggle(
            "Auto-refresh every 5 seconds",
            value=False
        )
    else:
        st.caption(
            "Saved metrics from a previous streaming replay."
        )

    @st.fragment(
        run_every=5 if auto_refresh else None
    )
    def streaming_dashboard():

        metrics = read_data(
            STREAM_GOLD / "agg_minute_metrics"
        )

        if metrics.empty:
            return

        metrics = metrics.sort_values("window_start")

        metrics["window"] = pd.to_datetime(
            metrics["window_start"],
            utc=True
        ).dt.strftime("%b %d, %H:%M UTC")

        total = metrics["total_spans"].sum()
        errors = metrics["error_spans"].sum()

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Events", f"{total:,}")
        c2.metric("Errors", f"{errors:,}")
        c3.metric(
            "Error Rate",
            f"{percentage(errors, total):.2f}%"
        )
        c4.metric("Time Windows", len(metrics))

        st.caption(
            f"Latest observed window: "
            f"{metrics['window_start'].max()}"
        )

        left, right = st.columns(2)

        with left:
            chart(px.bar(
                metrics,
                x="window",
                y="total_spans",
                title="Events per Minute"
            ))

        with right:
            chart(px.scatter(
                metrics,
                x="window",
                y="error_rate_pct",
                title="Streaming Error Rate (%)"
            ))

        chart(px.scatter(
            metrics,
            x="window",
            y=[
                "avg_duration_ms",
                "max_duration_ms"
            ],
            title="Streaming Latency (ms)"
        ))

        chart(px.bar(
            metrics,
            x="window",
            y=[
                "total_input_tokens",
                "total_output_tokens"
            ],
            title="Streaming Token Usage"
        ))

        display_table(metrics, ["window_start"])

    streaming_dashboard()


# 7. Pipeline Monitoring

elif page == "Pipeline Monitoring":

    st.title("Pipeline Monitoring")

    event_types = [
        "TASK_SUCCESS",
        "TASK_RETRY",
        "TASK_FAILED",
        "PIPELINE_SUCCESS",
        "PIPELINE_FAILED"
    ]

    if public_demo:

        st.caption("Controlled Airflow monitoring test results")

        summary_file = DEMO / "monitoring_summary.json"

        if not summary_file.exists():
            st.warning("Monitoring snapshot unavailable.")
            st.stop()

        with summary_file.open() as file:
            counts = json.load(file)

        st.info(
            "Failures shown here were deliberately triggered "
            "to validate retry and alerting behavior."
        )

    else:

        st.caption("Airflow execution events and local alerts")

        events = read_monitoring()

        if events.empty:
            st.warning("No monitoring events available.")
            st.stop()

        dags = [
            "All DAGs"
        ] + sorted(events["dag_id"].unique())

        selected = st.selectbox("Select DAG", dags)

        if selected != "All DAGs":
            events = events[
                events["dag_id"] == selected
            ]

        counts = (
            events["event_type"]
            .value_counts()
            .to_dict()
        )

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric("Task Success", counts.get("TASK_SUCCESS", 0))
    c2.metric("Retries", counts.get("TASK_RETRY", 0))
    c3.metric("Task Failed", counts.get("TASK_FAILED", 0))
    c4.metric("DAG Success", counts.get("PIPELINE_SUCCESS", 0))
    c5.metric("DAG Failed", counts.get("PIPELINE_FAILED", 0))

    distribution = pd.DataFrame({
        "event_type": event_types,
        "events": [
            counts.get(event, 0)
            for event in event_types
        ]
    })

    chart(px.bar(
        distribution,
        x="event_type",
        y="events",
        color="event_type",
        title="Pipeline Event Distribution",
        color_discrete_map={
            "TASK_SUCCESS": "#63744A",
            "TASK_RETRY": "#BE8A38",
            "TASK_FAILED": "#9B4A31",
            "PIPELINE_SUCCESS": "#4C706D",
            "PIPELINE_FAILED": "#6A526F"
        }
    ))

    if not public_demo:

        st.subheader("Recent Events")

        events["timestamp"] = pd.to_datetime(
            events["timestamp"],
            utc=True,
            errors="coerce"
        )

        display_table(
            events.sort_values(
                "timestamp",
                ascending=False
            )
        )


# 8. Footer

st.divider()

st.caption(
    "AgentPulse | Batch & Streaming Analytics | "
    "Delta Lake · Kafka · Spark · Airflow"
)