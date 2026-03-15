"""
Agent Debug Panel — Streamlit UI for inspecting agent state,
message history, tool calls, and memory contents.
"""
from __future__ import annotations

import json
import random
from datetime import datetime, timedelta

import streamlit as st

st.set_page_config(
    page_title="Agent Debug Panel",
    page_icon="🔍",
    layout="wide",
)

st.title("🔍 Agent Debug Panel")
st.caption("Inspect agent state, message history, tool calls, and memory")

# ─── Simulated Agent Data ─────────────────────────────────────────────────────

def get_agent_state() -> dict:
    return {
        "session_id": "sess-abc12345",
        "agent_type": "ResearchAgent",
        "model": "gpt-4o-2024-11-20",
        "status": "idle",
        "step_count": 7,
        "max_steps": 20,
        "started_at": (datetime.now() - timedelta(minutes=3)).isoformat(),
        "tokens_used": 3842,
        "cost_usd": 0.04821,
    }


def get_message_history() -> list[dict]:
    return [
        {
            "role": "system",
            "content": "You are a research assistant. Search the web and synthesize findings.",
            "timestamp": (datetime.now() - timedelta(minutes=3)).isoformat(),
        },
        {
            "role": "user",
            "content": "What are the latest advances in AI agents for 2025?",
            "timestamp": (datetime.now() - timedelta(minutes=2, seconds=55)).isoformat(),
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"name": "search_web", "args": {"query": "AI agents advances 2025"}}],
            "timestamp": (datetime.now() - timedelta(minutes=2, seconds=40)).isoformat(),
        },
        {
            "role": "tool",
            "name": "search_web",
            "content": "Found 10 results about AI agent frameworks, multi-agent systems...",
            "timestamp": (datetime.now() - timedelta(minutes=2, seconds=35)).isoformat(),
        },
        {
            "role": "assistant",
            "content": "Based on my research, the key advances in AI agents for 2025 include...",
            "timestamp": (datetime.now() - timedelta(minutes=1)).isoformat(),
        },
    ]


def get_tool_calls() -> list[dict]:
    return [
        {
            "id": "call_abc1",
            "name": "search_web",
            "args": {"query": "AI agents advances 2025"},
            "result": "10 results found",
            "duration_ms": 342,
            "status": "success",
            "timestamp": (datetime.now() - timedelta(minutes=2, seconds=40)).isoformat(),
        },
        {
            "id": "call_abc2",
            "name": "get_webpage",
            "args": {"url": "https://arxiv.org/abs/2501.12345"},
            "result": "Paper content retrieved (2,341 chars)",
            "duration_ms": 890,
            "status": "success",
            "timestamp": (datetime.now() - timedelta(minutes=2, seconds=20)).isoformat(),
        },
        {
            "id": "call_abc3",
            "name": "search_web",
            "args": {"query": "LangGraph LlamaIndex 2025 benchmarks"},
            "result": "8 results found",
            "duration_ms": 289,
            "status": "success",
            "timestamp": (datetime.now() - timedelta(minutes=2)).isoformat(),
        },
    ]


def get_memory_contents() -> dict:
    return {
        "working_memory": {
            "current_task": "Research AI agent advances",
            "findings_count": 3,
            "last_search_query": "LangGraph LlamaIndex 2025 benchmarks",
        },
        "episodic_memory": [
            {"turn": 1, "summary": "User asked about AI agents 2025", "tokens": 42},
            {"turn": 2, "summary": "Searched web, found 10 results", "tokens": 156},
            {"turn": 3, "summary": "Retrieved arxiv paper on agent benchmarks", "tokens": 234},
        ],
        "long_term_memory": {
            "entries": 12,
            "topics": ["AI agents", "LLMs", "Vector databases"],
            "oldest_entry": "2025-01-10",
        },
    }


# ─── Layout ───────────────────────────────────────────────────────────────────

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🏠 Agent State",
    "💬 Message History",
    "🔧 Tool Calls",
    "🧠 Memory",
    "⚙️ Configuration",
])

# ─── Tab 1: Agent State ───────────────────────────────────────────────────────

with tab1:
    state = get_agent_state()
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Session ID", state["session_id"][:12] + "...")
        st.metric("Agent Type", state["agent_type"])
    with col2:
        st.metric("Status", state["status"].upper())
        st.metric("Model", state["model"])
    with col3:
        st.metric("Steps", f"{state['step_count']} / {state['max_steps']}")
        st.metric("Tokens Used", f"{state['tokens_used']:,}")
    with col4:
        st.metric("Cost", f"${state['cost_usd']:.5f}")
        st.metric("Started", datetime.fromisoformat(state["started_at"]).strftime("%H:%M:%S"))

    st.divider()
    st.subheader("Raw State")
    st.json(state)

# ─── Tab 2: Message History ───────────────────────────────────────────────────

with tab2:
    messages = get_message_history()
    st.info(f"{len(messages)} messages in history")

    for msg in messages:
        role = msg["role"]
        ts = datetime.fromisoformat(msg["timestamp"]).strftime("%H:%M:%S")

        if role == "system":
            with st.expander(f"⚙️ System Prompt [{ts}]"):
                st.code(msg["content"], language="text")
        elif role == "user":
            st.markdown(f"**👤 User** `{ts}`")
            st.info(msg["content"])
        elif role == "assistant":
            st.markdown(f"**🤖 Assistant** `{ts}`")
            if msg.get("tool_calls"):
                for tc in msg["tool_calls"]:
                    st.warning(f"🔧 Tool Call: `{tc['name']}({json.dumps(tc['args'])})`")
            if msg.get("content"):
                st.success(msg["content"][:500] + ("..." if len(msg.get("content", "")) > 500 else ""))
        elif role == "tool":
            with st.expander(f"🔧 Tool Result: {msg.get('name', 'unknown')} [{ts}]"):
                st.text(msg["content"])
        st.write("")

# ─── Tab 3: Tool Calls ────────────────────────────────────────────────────────

with tab3:
    tool_calls = get_tool_calls()
    col_a, col_b = st.columns(2)
    with col_a:
        st.metric("Total Tool Calls", len(tool_calls))
        st.metric("Success Rate", "100%")
    with col_b:
        avg_duration = sum(t["duration_ms"] for t in tool_calls) / len(tool_calls)
        st.metric("Avg Duration", f"{avg_duration:.0f}ms")
        total_duration = sum(t["duration_ms"] for t in tool_calls)
        st.metric("Total Duration", f"{total_duration}ms")

    st.divider()

    for tc in tool_calls:
        with st.expander(f"{'✅' if tc['status'] == 'success' else '❌'} {tc['name']} — {tc['duration_ms']}ms"):
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Input:**")
                st.json(tc["args"])
            with col2:
                st.markdown("**Output:**")
                st.text(tc["result"])
            st.caption(f"Call ID: {tc['id']} | {tc['timestamp']}")

# ─── Tab 4: Memory ────────────────────────────────────────────────────────────

with tab4:
    memory = get_memory_contents()

    st.subheader("Working Memory")
    st.json(memory["working_memory"])

    st.subheader("Episodic Memory")
    for entry in memory["episodic_memory"]:
        st.markdown(f"**Turn {entry['turn']}** — {entry['summary']} _{entry['tokens']} tokens_")

    st.subheader("Long-Term Memory")
    lt = memory["long_term_memory"]
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Entries", lt["entries"])
    with col2:
        st.metric("Topics", len(lt["topics"]))
    with col3:
        st.metric("Oldest", lt["oldest_entry"])
    st.write("Topics:", ", ".join(lt["topics"]))

    if st.button("🗑️ Clear Memory", type="secondary"):
        st.warning("Memory cleared (simulated)")

# ─── Tab 5: Configuration ─────────────────────────────────────────────────────

with tab5:
    st.subheader("Agent Configuration")
    with st.form("agent_config"):
        model = st.selectbox("Model", ["gpt-4o", "gpt-4o-mini", "claude-3-5-sonnet", "gemini-1.5-pro"])
        temperature = st.slider("Temperature", 0.0, 2.0, 0.0, 0.1)
        max_tokens = st.number_input("Max Tokens", 256, 8192, 4096)
        max_steps = st.number_input("Max Steps", 1, 50, 20)
        verbose = st.checkbox("Verbose Mode", value=True)
        submitted = st.form_submit_button("Apply Configuration")
        if submitted:
            st.success("Configuration updated!")
            st.json({
                "model": model,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "max_steps": max_steps,
                "verbose": verbose,
            })
