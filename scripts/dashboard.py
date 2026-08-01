#!/usr/bin/env python3
"""Interactive Streamlit dashboard for server failure prediction."""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore", category=FutureWarning)

from src.data.loader import DataLoader
from src.evaluation.metrics import DowntimeEvaluator
from src.pipeline import ServerFailurePipeline

MODEL_DIR = ROOT / "models" / "saved"
RISK_COLORS = {
    "low": "#22c55e",
    "medium": "#eab308",
    "high": "#f97316",
    "critical": "#ef4444",
}


def init_session_state() -> None:
    defaults = {
        "pipeline": None,
        "data": None,
        "predictions": None,
        "eval_result": None,
        "train_metrics": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def risk_gauge(probability: float) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=probability * 100,
            number={"suffix": "%", "font": {"size": 36}},
            title={"text": "Failure Probability", "font": {"size": 18}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#6366f1"},
                "steps": [
                    {"range": [0, 25], "color": "#dcfce7"},
                    {"range": [25, 50], "color": "#fef9c3"},
                    {"range": [50, 75], "color": "#ffedd5"},
                    {"range": [75, 100], "color": "#fee2e2"},
                ],
                "threshold": {
                    "line": {"color": "#ef4444", "width": 4},
                    "thickness": 0.8,
                    "value": 75,
                },
            },
        )
    )
    fig.update_layout(height=280, margin=dict(t=40, b=20, l=30, r=30))
    return fig


def metric_sparkline(metrics: pd.DataFrame, column: str, title: str, color: str) -> go.Figure:
    df = metrics.sort_values("timestamp")
    fig = px.line(df, x="timestamp", y=column, title=title)
    fig.update_traces(line_color=color, line_width=2)
    fig.update_layout(
        height=220,
        margin=dict(t=40, b=20, l=20, r=20),
        xaxis_title="",
        yaxis_title="",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def run_pipeline(num_clients: int, servers_per_dc: int, adapt: bool) -> None:
    with st.spinner("Generating monitoring data..."):
        pipeline = ServerFailurePipeline()
        data = pipeline.generate_data(
            num_clients=num_clients,
            servers_per_datacenter=servers_per_dc,
        )

    with st.spinner("Training model..."):
        train_result = pipeline.train(data)
        if adapt and pipeline.adapter:
            pipeline.adapt_to_clients(data)

    with st.spinner("Running predictions..."):
        predictions = pipeline.predict(data)
        eval_result = pipeline.evaluate(data)

    pipeline.save(MODEL_DIR)
    st.session_state.pipeline = pipeline
    st.session_state.data = data
    st.session_state.predictions = predictions
    st.session_state.eval_result = eval_result
    st.session_state.train_metrics = train_result


def load_saved_model(data_source: str, num_clients: int, servers_per_dc: int) -> None:
    pipeline = ServerFailurePipeline()
    if not (MODEL_DIR / "model" / "model.joblib").exists():
        st.error("No saved model found. Train a model first.")
        return

    pipeline.load(MODEL_DIR)

    if data_source == "Generate fresh synthetic data":
        data = pipeline.generate_data(
            num_clients=num_clients,
            servers_per_datacenter=servers_per_dc,
        )
    else:
        st.error("Upload CSV data in a future version. Using synthetic data for now.")
        data = pipeline.generate_data(num_clients=2, servers_per_datacenter=20)

    predictions = pipeline.predict(data)
    eval_result = pipeline.evaluate(data)

    st.session_state.pipeline = pipeline
    st.session_state.data = data
    st.session_state.predictions = predictions
    st.session_state.eval_result = eval_result


def merge_predictions_with_labels(predictions: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    merged = predictions.merge(
        labels[["client_id", "datacenter_id", "server_id", "will_fail", "server_key"]],
        on=["client_id", "datacenter_id", "server_id"],
        how="left",
    )
    merged["server_label"] = merged.apply(
        lambda r: f"client{int(r['client_id'])}_dc{int(r['datacenter_id'])}_srv{int(r['server_id'])}",
        axis=1,
    )
    return merged


def sidebar() -> dict:
    st.sidebar.title("Control Panel")
    st.sidebar.markdown("Configure data, train or load the model, and set alert thresholds.")

    num_clients = st.sidebar.slider("Clients", 1, 10, 5)
    servers_per_dc = st.sidebar.slider("Servers per datacenter", 10, 100, 30, step=10)
    threshold = st.sidebar.slider("Alert threshold", 0.0, 1.0, 0.5, 0.05)
    adapt = st.sidebar.checkbox("Enable client adaptation", value=True)

    st.sidebar.divider()
    col1, col2 = st.sidebar.columns(2)
    if col1.button("Train & Run", type="primary", use_container_width=True):
        run_pipeline(num_clients, servers_per_dc, adapt)
        st.sidebar.success("Pipeline ready!")
    if col2.button("Load Model", use_container_width=True):
        load_saved_model("Generate fresh synthetic data", num_clients, servers_per_dc)
        st.sidebar.success("Model loaded!")

    return {"threshold": threshold, "num_clients": num_clients, "servers_per_dc": servers_per_dc}


def page_overview(merged: pd.DataFrame, data: dict, eval_result: dict, threshold: float) -> None:
    st.header("Fleet Overview")

    n_servers = len(merged)
    n_failures = int(merged["will_fail"].sum())
    n_at_risk = int((merged["failure_probability"] >= threshold).sum())
    downtime = eval_result["downtime_metrics"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Servers", f"{n_servers:,}")
    c2.metric("Actual Failures", n_failures)
    c3.metric("At-Risk (above threshold)", n_at_risk)
    c4.metric(
        "Downtime Reduction",
        f"{downtime.downtime_reduction_pct:.1%}",
        delta="Target: 40%",
        delta_color="normal" if downtime.meets_target else "inverse",
    )

    col_left, col_right = st.columns(2)

    risk_counts = merged["risk_level"].astype(str).value_counts().reset_index()
    risk_counts.columns = ["Risk Level", "Count"]
    risk_counts["Color"] = risk_counts["Risk Level"].map(RISK_COLORS)

    fig_risk = px.bar(
        risk_counts,
        x="Risk Level",
        y="Count",
        color="Risk Level",
        color_discrete_map=RISK_COLORS,
        title="Servers by Risk Level",
    )
    fig_risk.update_layout(showlegend=False, height=350)
    col_left.plotly_chart(fig_risk, use_container_width=True)

    fig_hist = px.histogram(
        merged,
        x="failure_probability",
        nbins=30,
        title="Failure Probability Distribution",
        color_discrete_sequence=["#6366f1"],
    )
    fig_hist.add_vline(x=threshold, line_dash="dash", line_color="#ef4444", annotation_text="Threshold")
    fig_hist.update_layout(height=350)
    col_right.plotly_chart(fig_hist, use_container_width=True)

    by_client = (
        merged.groupby("client_id")
        .agg(
            servers=("failure_probability", "count"),
            avg_risk=("failure_probability", "mean"),
            failures=("will_fail", "sum"),
            at_risk=("failure_probability", lambda s: (s >= threshold).sum()),
        )
        .reset_index()
    )
    fig_client = px.bar(
        by_client,
        x="client_id",
        y=["failures", "at_risk"],
        barmode="group",
        title="Failures vs At-Risk by Client",
        labels={"value": "Count", "client_id": "Client ID", "variable": "Category"},
        color_discrete_map={"failures": "#ef4444", "at_risk": "#f97316"},
    )
    fig_client.update_layout(height=350)
    st.plotly_chart(fig_client, use_container_width=True)

    missing_rate = (
        data["metrics"][["memory_usage_pct", "disk_io_mbps", "network_latency_ms"]]
        .isna()
        .mean()
        .mean()
    )
    st.caption(
        f"Dataset: {data['labels']['client_id'].nunique()} clients · "
        f"{len(data['metrics']):,} metric records · "
        f"{missing_rate:.1%} missing data"
    )


def page_explorer(merged: pd.DataFrame, threshold: float) -> None:
    st.header("Server Explorer")

    f1, f2, f3, f4 = st.columns(4)
    clients = ["All"] + sorted(merged["client_id"].unique().tolist())
    risk_levels = ["All", "low", "medium", "high", "critical"]

    sel_client = f1.selectbox("Client", clients)
    sel_risk = f2.selectbox("Risk Level", risk_levels)
    min_prob = f3.slider("Min probability", 0.0, 1.0, 0.0, 0.05)
    only_failures = f4.checkbox("Show actual failures only")

    filtered = merged.copy()
    if sel_client != "All":
        filtered = filtered[filtered["client_id"] == int(sel_client)]
    if sel_risk != "All":
        filtered = filtered[filtered["risk_level"].astype(str) == sel_risk]
    filtered = filtered[filtered["failure_probability"] >= min_prob]
    if only_failures:
        filtered = filtered[filtered["will_fail"] == 1]

    filtered = filtered.sort_values("failure_probability", ascending=False)
    st.markdown(f"**{len(filtered)}** servers match filters")

    display_cols = [
        "server_label",
        "client_id",
        "datacenter_id",
        "server_id",
        "failure_probability",
        "risk_level",
        "will_fail",
    ]
    st.dataframe(
        filtered[display_cols].rename(
            columns={
                "server_label": "Server",
                "failure_probability": "Probability",
                "risk_level": "Risk",
                "will_fail": "Actual Failure",
            }
        ),
        use_container_width=True,
        height=400,
    )

    if len(filtered) > 0:
        st.download_button(
            "Download filtered results (CSV)",
            filtered.to_csv(index=False),
            file_name="server_predictions.csv",
            mime="text/csv",
        )


def page_server_detail(data: dict, pipeline: ServerFailurePipeline, merged: pd.DataFrame) -> None:
    st.header("Server Detail")

    server_options = merged.sort_values("failure_probability", ascending=False)["server_label"].tolist()
    selected = st.selectbox("Select server", server_options)

    row = merged[merged["server_label"] == selected].iloc[0]
    client_id = int(row["client_id"])
    dc_id = int(row["datacenter_id"])
    server_id = int(row["server_id"])

    c1, c2, c3 = st.columns([1, 1, 1])
    with c1:
        st.plotly_chart(risk_gauge(row["failure_probability"]), use_container_width=True)
    with c2:
        st.metric("Risk Level", str(row["risk_level"]).upper())
        st.metric("Actual Failure", "Yes" if row["will_fail"] else "No")
    with c3:
        result = pipeline.predict_server(data, client_id, dc_id, server_id)
        st.metric("Inference Time", f"{result['prediction_time_seconds']:.4f}s")
        st.metric("Server Key", selected)

    metrics = data["metrics"][
        (data["metrics"]["client_id"] == client_id)
        & (data["metrics"]["datacenter_id"] == dc_id)
        & (data["metrics"]["server_id"] == server_id)
    ]
    errors = data["error_logs"][
        (data["error_logs"]["client_id"] == client_id)
        & (data["error_logs"]["datacenter_id"] == dc_id)
        & (data["error_logs"]["server_id"] == server_id)
    ]
    crashes = data["crash_logs"][
        (data["crash_logs"]["client_id"] == client_id)
        & (data["crash_logs"]["datacenter_id"] == dc_id)
        & (data["crash_logs"]["server_id"] == server_id)
    ]

    m1, m2, m3 = st.columns(3)
    m1.plotly_chart(metric_sparkline(metrics, "memory_usage_pct", "Memory Usage (%)", "#6366f1"))
    m2.plotly_chart(metric_sparkline(metrics, "disk_io_mbps", "Disk I/O (MB/s)", "#8b5cf6"))
    m3.plotly_chart(metric_sparkline(metrics, "network_latency_ms", "Network Latency (ms)", "#06b6d4"))

    log_col1, log_col2 = st.columns(2)
    with log_col1:
        st.subheader(f"Error Logs ({len(errors)})")
        if errors.empty:
            st.info("No error logs for this server.")
        else:
            st.dataframe(errors[["timestamp", "message"]], use_container_width=True, height=200)
    with log_col2:
        st.subheader(f"Crash Logs ({len(crashes)})")
        if crashes.empty:
            st.info("No crash logs for this server.")
        else:
            st.dataframe(crashes[["timestamp", "message"]], use_container_width=True, height=200)


def page_model_performance(eval_result: dict, pipeline: ServerFailurePipeline) -> None:
    st.header("Model Performance")

    mm = eval_result["model_metrics"]
    latency = eval_result["latency_report"]
    downtime = eval_result["downtime_metrics"]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("F1 Score", f"{mm['f1']:.3f}")
    c2.metric("Precision", f"{mm['precision']:.3f}")
    c3.metric("Recall", f"{mm['recall']:.3f}")
    c4.metric("ROC-AUC", f"{mm['roc_auc']:.3f}")
    c5.metric("Max Latency", f"{latency['max_seconds']:.3f}s")

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Confusion Matrix")
        cm_data = pd.DataFrame(
            {
                "Category": ["True Positives", "False Positives", "False Negatives"],
                "Count": [
                    downtime.true_positives,
                    downtime.false_positives,
                    downtime.false_negatives,
                ],
            }
        )
        fig_cm = px.bar(cm_data, x="Category", y="Count", color="Category", title="Prediction Outcomes")
        st.plotly_chart(fig_cm, use_container_width=True)

    with col_b:
        st.subheader("Latency Distribution")
        lat_df = pd.DataFrame({"metric": ["Mean", "P95", "Max"], "seconds": [
            latency["mean_seconds"],
            latency["p95_seconds"],
            latency["max_seconds"],
        ]})
        fig_lat = px.bar(lat_df, x="metric", y="seconds", title="Inference Latency (seconds)")
        fig_lat.add_hline(y=5.0, line_dash="dash", line_color="red", annotation_text="5s limit")
        st.plotly_chart(fig_lat, use_container_width=True)

    st.subheader("Top Feature Importances")
    importance = pipeline.predictor.get_feature_importance(15)
    fig_imp = px.bar(
        importance,
        x="importance",
        y="feature",
        orientation="h",
        title="Top 15 Features Driving Predictions",
        color_discrete_sequence=["#6366f1"],
    )
    fig_imp.update_layout(yaxis={"categoryorder": "total ascending"}, height=450)
    st.plotly_chart(fig_imp, use_container_width=True)

    with st.expander("Full downtime evaluation report"):
        st.code(eval_result["downtime_report"])


def main() -> None:
    st.set_page_config(
        page_title="Server Failure Prediction Dashboard",
        page_icon="🖥️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    init_session_state()

    st.markdown(
        """
        <div style="background: linear-gradient(90deg, #6366f1 0%, #8b5cf6 100%);
                    padding: 1.2rem 1.5rem; border-radius: 10px; margin-bottom: 1rem;">
            <h1 style="color: white; margin: 0; font-size: 1.8rem;">
                Enterprise Server Failure Prediction
            </h1>
            <p style="color: #e0e7ff; margin: 0.4rem 0 0 0;">
                Global data center monitoring · ML-powered failure forecasting · NOT a medical app
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        "Predict server failures across **10 clients** and **5,000+ servers**. "
        "Use the sidebar → **Train & Run** to start."
    )

    settings = sidebar()

    if st.session_state.predictions is None:
        st.info("Click **Train & Run** or **Load Model** in the sidebar to get started.")
        st.markdown(
            """
            ### What you can do here
            - **Fleet Overview** — risk distribution, downtime reduction, client breakdown
            - **Server Explorer** — filter and export at-risk servers
            - **Server Detail** — metrics charts, logs, and failure probability gauge
            - **Model Performance** — F1, latency, feature importance
            """
        )
        return

    merged = merge_predictions_with_labels(
        st.session_state.predictions,
        st.session_state.data["labels"],
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Fleet Overview", "Server Explorer", "Server Detail", "Model Performance"]
    )
    with tab1:
        page_overview(merged, st.session_state.data, st.session_state.eval_result, settings["threshold"])
    with tab2:
        page_explorer(merged, settings["threshold"])
    with tab3:
        page_server_detail(st.session_state.data, st.session_state.pipeline, merged)
    with tab4:
        page_model_performance(st.session_state.eval_result, st.session_state.pipeline)


if __name__ == "__main__":
    main()
