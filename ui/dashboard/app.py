"""
Streamlit dashboard for monitoring AI agent systems.
Displays real-time metrics, request logs, cost analysis, and system health.
"""
from __future__ import annotations

import random
import time
from datetime import datetime, timedelta

import pandas as pd
import streamlit as st

# ─── Page Configuration ───────────────────────────────────────────────────────

st.set_page_config(
    page_title="Agentic Stack 2026 — Dashboard",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────

st.markdown("""
<style>
    .metric-card {
        background: #1e1e2e;
        border-radius: 8px;
        padding: 16px;
        border-left: 4px solid #6366f1;
    }
    .status-ok { color: #22c55e; }
    .status-warn { color: #eab308; }
    .status-error { color: #ef4444; }
    .sidebar-title { font-size: 0.8rem; color: #888; text-transform: uppercase; }
</style>
""", unsafe_allow_html=True)


# ─── Simulated Data Sources ───────────────────────────────────────────────────

def get_metrics() -> dict:
    """Simulated real-time metrics. Replace with Prometheus queries."""
    return {
        "active_agents": random.randint(3, 12),
        "requests_per_minute": random.randint(45, 120),
        "avg_latency_ms": random.randint(800, 2500),
        "error_rate": round(random.uniform(0.1, 3.5), 2),
        "total_tokens_today": random.randint(500_000, 2_000_000),
        "cost_today_usd": round(random.uniform(2.0, 15.0), 2),
        "success_rate": round(random.uniform(96.0, 99.9), 2),
    }


def get_latency_timeseries(minutes: int = 60) -> pd.DataFrame:
    """Generate simulated latency time series."""
    now = datetime.now()
    times = [now - timedelta(minutes=i) for i in range(minutes, 0, -1)]
    data = []
    for t in times:
        data.append({
            "time": t,
            "p50_ms": random.randint(400, 800),
            "p95_ms": random.randint(1200, 2500),
            "p99_ms": random.randint(2500, 5000),
        })
    return pd.DataFrame(data)


def get_model_usage() -> pd.DataFrame:
    """Simulated model usage breakdown."""
    return pd.DataFrame([
        {"model": "gpt-4o", "requests": 1240, "tokens": 892_000, "cost_usd": 8.34},
        {"model": "gpt-4o-mini", "requests": 3450, "tokens": 456_000, "cost_usd": 1.23},
        {"model": "claude-3-5-sonnet", "requests": 320, "tokens": 234_000, "cost_usd": 3.12},
        {"model": "gemini-1.5-pro", "requests": 180, "tokens": 145_000, "cost_usd": 0.89},
    ])


def get_recent_requests(n: int = 20) -> pd.DataFrame:
    """Simulated recent request log."""
    agents = ["ResearchAgent", "RAGAgent", "ConversationAgent", "AnalysisAgent"]
    statuses = ["success"] * 9 + ["error"]
    rows = []
    for i in range(n):
        rows.append({
            "time": (datetime.now() - timedelta(seconds=i * 15)).strftime("%H:%M:%S"),
            "agent": random.choice(agents),
            "latency_ms": random.randint(200, 4000),
            "tokens": random.randint(100, 2000),
            "status": random.choice(statuses),
            "model": random.choice(["gpt-4o", "gpt-4o-mini"]),
        })
    return pd.DataFrame(rows)


def get_agent_health() -> list[dict]:
    """Simulated agent health status."""
    return [
        {"name": "ResearchAgent", "status": "healthy", "uptime": "2h 34m", "requests": 145},
        {"name": "RAGAgent", "status": "healthy", "uptime": "2h 34m", "requests": 892},
        {"name": "ConversationAgent", "status": "healthy", "uptime": "1h 12m", "requests": 234},
        {"name": "AnalysisAgent", "status": "degraded", "uptime": "0h 45m", "requests": 56},
    ]


# ─── Sidebar ─────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("🤖 Agentic Stack")
    st.caption("Monitoring Dashboard")
    st.divider()

    st.markdown('<p class="sidebar-title">Filters</p>', unsafe_allow_html=True)
    time_range = st.selectbox("Time Range", ["Last 15 min", "Last 1 hour", "Last 6 hours", "Last 24 hours"])
    agent_filter = st.multiselect(
        "Agents",
        ["ResearchAgent", "RAGAgent", "ConversationAgent", "AnalysisAgent"],
        default=["ResearchAgent", "RAGAgent", "ConversationAgent", "AnalysisAgent"],
    )

    st.divider()
    auto_refresh = st.checkbox("Auto-refresh (30s)", value=True)
    if st.button("🔄 Refresh Now"):
        st.rerun()


# ─── Main Content ─────────────────────────────────────────────────────────────

st.title("🤖 Agentic Stack 2026 — Monitoring")
st.caption(f"Last updated: {datetime.now().strftime('%H:%M:%S')}")

metrics = get_metrics()

# ─── KPI Row ─────────────────────────────────────────────────────────────────

col1, col2, col3, col4, col5, col6 = st.columns(6)

with col1:
    st.metric("Active Agents", metrics["active_agents"], delta="+1")
with col2:
    st.metric("Requests/min", metrics["requests_per_minute"], delta="+5")
with col3:
    latency = metrics["avg_latency_ms"]
    delta_color = "inverse"
    st.metric("Avg Latency", f"{latency}ms", delta=f"{random.randint(-100, 100)}ms", delta_color=delta_color)
with col4:
    st.metric("Error Rate", f"{metrics['error_rate']}%", delta=f"{round(random.uniform(-0.5, 0.5), 2)}%", delta_color="inverse")
with col5:
    st.metric("Success Rate", f"{metrics['success_rate']}%")
with col6:
    st.metric("Cost Today", f"${metrics['cost_today_usd']}", delta=f"+${round(random.uniform(0.1, 0.5), 2)}")

st.divider()

# ─── Charts Row ──────────────────────────────────────────────────────────────

col_left, col_right = st.columns([2, 1])

with col_left:
    st.subheader("📈 Latency Over Time")
    df_latency = get_latency_timeseries(60)
    st.line_chart(df_latency.set_index("time")[["p50_ms", "p95_ms", "p99_ms"]])

with col_right:
    st.subheader("💰 Cost by Model")
    df_models = get_model_usage()
    st.bar_chart(df_models.set_index("model")["cost_usd"])

# ─── Agent Health ─────────────────────────────────────────────────────────────

st.subheader("🏥 Agent Health")
health_data = get_agent_health()
cols = st.columns(len(health_data))
for col, agent in zip(cols, health_data):
    with col:
        status_emoji = "🟢" if agent["status"] == "healthy" else "🟡"
        st.markdown(f"**{status_emoji} {agent['name']}**")
        st.caption(f"Status: {agent['status']}")
        st.caption(f"Uptime: {agent['uptime']}")
        st.caption(f"Requests: {agent['requests']}")

st.divider()

# ─── Request Log ─────────────────────────────────────────────────────────────

col_log, col_models = st.columns([3, 1])

with col_log:
    st.subheader("📋 Recent Requests")
    df_requests = get_recent_requests(20)

    def color_status(val):
        color = "green" if val == "success" else "red"
        return f"color: {color}"

    st.dataframe(
        df_requests.style.applymap(color_status, subset=["status"]),
        use_container_width=True,
        height=400,
    )

with col_models:
    st.subheader("🔢 Model Usage")
    df_models = get_model_usage()
    for _, row in df_models.iterrows():
        st.markdown(f"**{row['model']}**")
        st.progress(row["requests"] / df_models["requests"].max())
        st.caption(f"{row['requests']} requests · ${row['cost_usd']:.2f}")
        st.write("")

# ─── Token Usage ─────────────────────────────────────────────────────────────

st.subheader("🔤 Token Usage Today")
col_t1, col_t2 = st.columns(2)
with col_t1:
    total_tokens = metrics["total_tokens_today"]
    st.metric("Total Tokens", f"{total_tokens:,}")
    df_tokens = get_model_usage()
    st.bar_chart(df_tokens.set_index("model")["tokens"])
with col_t2:
    budget = 5_000_000
    usage_pct = total_tokens / budget
    st.metric("Budget Used", f"{usage_pct:.1%}", f"of {budget:,} tokens")
    st.progress(min(usage_pct, 1.0))

# ─── Auto-refresh ────────────────────────────────────────────────────────────

if auto_refresh:
    time.sleep(30)
    st.rerun()
