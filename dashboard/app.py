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


# 2. Data access

def read_delta(path):
    if not (path / "_delta_log").exists():
        st.warning(f"Delta table not found: {path.name}")
        return pd.DataFrame()

    return (
        DeltaTable(str(path))
        .to_pyarrow_dataset()
        .to_table()
        .to_pandas()
    )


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


def percentage(numerator, denominator):
    if denominator == 0:
        return 0.0

    return numerator / denominator * 100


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

        margin=dict(l=20, r=20, t=60, b=30),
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

    if fig.layout.xaxis.title.text == "window_start":

        fig.update_xaxes(
            type="category",
            title_text="Observed Windows (UTC)",
            tickangle=-30
        )

        fig.update_traces(
            mode="markers",
            selector=dict(type="scatter")
        )

    st.plotly_chart(fig, theme=None)

# 3. Navigation

st.sidebar.title("AgentPulse")
st.sidebar.caption("AI Agent Observability Platform")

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
st.sidebar.button("Refresh data")
st.sidebar.caption("Data source: Delta Lake")

# 4. Agent performance

if page == "Agent Performance":

    st.title("Agent Performance")
    st.caption("Historical performance across AI agents")

    benchmark = read_delta(
        GOLD / "agg_benchmark_performance"
    )

    model = read_delta(
        GOLD / "agg_model_performance"
    )

    harness = read_delta(
        GOLD / "agg_harness_performance"
    )

    if benchmark.empty or model.empty or harness.empty:
        st.stop()

    total_sessions = benchmark["total_sessions"].sum()
    total_spans = benchmark["total_spans"].sum()
    total_tokens = benchmark["total_tokens"].sum()

    a, b, c, d = st.columns(4)

    a.metric("Total Sessions", f"{total_sessions:,.0f}")
    b.metric("Total Spans", f"{total_spans:,.0f}")
    c.metric("AI Models", model["model"].nunique())
    d.metric("Total Tokens", f"{total_tokens:,.0f}")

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
                title="Sessions by Benchmark"
            ))

        with right:
            chart(px.bar(
                benchmark,
                x="benchmark",
                y="success_rate_pct",
                title="Benchmark Success Rate (%)"
            ))

        st.dataframe(benchmark, hide_index=True)

    with tab2:

        st.caption(
            "A session may be associated with multiple models. "
            "Model-associated success rates are not causal measures."
        )

        left, right = st.columns(2)

        with left:
            chart(px.bar(
                model,
                x="model",
                y="associated_success_rate_pct",
                title="Associated Success Rate (%)"
            ))

        with right:
            chart(px.bar(
                model,
                x="model",
                y="p95_span_duration_ms",
                title="P95 Span Latency (ms)"
            ))

        chart(px.bar(
            model,
            x="model",
            y="model_tagged_spans",
            title="Model-Tagged Spans"
        ))

        st.dataframe(model, hide_index=True)

    with tab3:

        options = sorted(
            harness["benchmark"].dropna().unique()
        )

        selected = st.multiselect(
            "Filter by Benchmark",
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

        st.dataframe(filtered, hide_index=True)


# 5. Reliability analytics

elif page == "Reliability Analytics":

    st.title("Reliability Analytics")
    st.caption("Historical reliability and outcome trends")

    daily = read_delta(
        GOLD / "agg_daily_reliability"
    )

    if daily.empty:
        st.stop()

    daily["date_value"] = pd.to_datetime(
        daily["date_value"]
    )

    daily = daily.sort_values("date_value")

    successes = daily["successful_sessions"].sum()
    failures = daily["failed_sessions"].sum()
    known = daily["known_outcomes"].sum()

    a, b, c, d = st.columns(4)

    a.metric(
        "Success Rate",
        f"{percentage(successes, known):.2f}%"
    )

    b.metric("Successful Sessions", f"{successes:,.0f}")
    c.metric("Failed Sessions", f"{failures:,.0f}")
    d.metric("Known Outcomes", f"{known:,.0f}")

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
        y=[
            "successful_sessions",
            "failed_sessions"
        ],
        title="Daily Session Outcomes"
    ))

    chart(px.line(
        daily,
        x="date_value",
        y="total_tokens",
        title="Daily Token Usage"
    ))

    st.dataframe(daily, hide_index=True)


# 6. Live streaming

elif page == "Live Streaming":

    st.title("Live Streaming")
    st.caption("Kafka and Spark Structured Streaming metrics")

    auto_refresh = st.toggle(
        "Auto-refresh every 5 seconds",
        value=False
    )

    @st.fragment(
        run_every=5 if auto_refresh else None
    )
    def streaming_dashboard():

        live = read_delta(
            STREAM_GOLD / "agg_minute_metrics"
        )

        if live.empty:
            st.info("Waiting for streaming data.")
            return

        live = live.sort_values("window_start")

        events = live["total_spans"].sum()
        errors = live["error_spans"].sum()

        a, b, c, d = st.columns(4)

        a.metric("Aggregated Events", f"{events:,.0f}")
        b.metric("Error Events", f"{errors:,.0f}")

        c.metric(
            "Error Rate",
            f"{percentage(errors, events):.2f}%"
        )

        d.metric("Time Windows", len(live))

        st.caption(
            "Latest window: "
            + str(live["window_start"].max())
        )

        left, right = st.columns(2)

        with left:
            chart(px.bar(
                live,
                x="window_start",
                y="total_spans",
                title="Events per Minute"
            ))

        with right:
            chart(px.line(
                live,
                x="window_start",
                y="error_rate_pct",
                markers=True,
                title="Streaming Error Rate (%)"
            ))

        chart(px.line(
            live,
            x="window_start",
            y=[
                "avg_duration_ms",
                "max_duration_ms"
            ],
            markers=True,
            title="Streaming Latency (ms)"
        ))

        chart(px.bar(
            live,
            x="window_start",
            y=[
                "total_input_tokens",
                "total_output_tokens"
            ],
            title="Streaming Token Usage"
        ))

        st.dataframe(live, hide_index=True)

    streaming_dashboard()


# 7. Pipeline monitoring

elif page == "Pipeline Monitoring":

    st.title("Pipeline Monitoring")
    st.caption("Airflow execution events and local alerts")

    events = read_monitoring()

    if events.empty:
        st.info("No monitoring events recorded yet.")
        st.stop()

    events["timestamp"] = pd.to_datetime(
        events["timestamp"],
        utc=True,
        errors="coerce"
    )

    dag_options = ["All DAGs"] + sorted(
        events["dag_id"].dropna().unique()
    )

    selected_dag = st.selectbox(
        "Select DAG",
        dag_options
    )

    if selected_dag != "All DAGs":
        events = events[
            events["dag_id"] == selected_dag
        ]

    counts = events["event_type"].value_counts()

    a, b, c, d = st.columns(4)

    a.metric(
        "Task Success Events",
        int(counts.get("TASK_SUCCESS", 0))
    )

    b.metric(
        "Retry Events",
        int(counts.get("TASK_RETRY", 0))
    )

    c.metric(
        "Task Failure Events",
        int(counts.get("TASK_FAILED", 0))
    )

    d.metric(
        "Pipeline Failure Events",
        int(counts.get("PIPELINE_FAILED", 0))
    )

    summary = (
        counts
        .rename_axis("event_type")
        .reset_index(name="events")
    )

    chart(px.bar(
        summary,
        x="event_type",
        y="events",
        color="event_type",
        title="Pipeline Event Distribution"
    ))

    st.info(
        "Monitoring test DAG failures may be "
        "intentionally simulated."
    )

    st.subheader("Recent Execution Events")

    st.dataframe(
        events.sort_values(
            "timestamp",
            ascending=False
        ),
        hide_index=True
    )


# 8. Footer

st.divider()
st.caption(
    "AgentPulse | Batch & Streaming Analytics | "
    "Delta Lake • Kafka • Spark • Airflow"
)