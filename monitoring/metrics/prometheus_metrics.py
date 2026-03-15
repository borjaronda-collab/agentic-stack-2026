"""
Prometheus Metrics: Agent monitoring metrics for Prometheus scraping.

Defines and registers metrics for agent request rates, latency,
token usage, error rates, and active sessions.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Generator

from prometheus_client import (
    Counter,
    Gauge,
    Histogram,
    Info,
    REGISTRY,
    generate_latest,
    start_http_server,
)

# ---------------------------------------------------------------------------
# Metric definitions
# ---------------------------------------------------------------------------

REQUEST_COUNT = Counter(
    "agent_requests_total",
    "Total number of agent requests",
    ["agent_name", "status"],
)

REQUEST_DURATION = Histogram(
    "agent_request_duration_seconds",
    "Agent request duration in seconds",
    ["agent_name"],
    buckets=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0],
)

LLM_TOKENS = Counter(
    "agent_llm_tokens_total",
    "Total LLM tokens consumed",
    ["model", "token_type"],  # token_type: "prompt", "completion"
)

LLM_CALL_DURATION = Histogram(
    "agent_llm_call_duration_seconds",
    "LLM API call duration in seconds",
    ["model"],
    buckets=[0.1, 0.5, 1.0, 2.0, 5.0, 15.0, 30.0],
)

TOOL_CALLS = Counter(
    "agent_tool_calls_total",
    "Total tool calls made by agents",
    ["tool_name", "status"],
)

TOOL_DURATION = Histogram(
    "agent_tool_duration_seconds",
    "Tool execution duration in seconds",
    ["tool_name"],
    buckets=[0.001, 0.01, 0.1, 0.5, 1.0, 5.0, 30.0],
)

ACTIVE_SESSIONS = Gauge(
    "agent_active_sessions",
    "Number of currently active agent sessions",
    ["agent_name"],
)

MEMORY_USAGE = Gauge(
    "agent_memory_items_total",
    "Number of items in agent memory",
    ["memory_type"],  # "working", "session", "episodic", "long_term"
)

ERROR_COUNT = Counter(
    "agent_errors_total",
    "Total number of agent errors",
    ["agent_name", "error_type"],
)

RAG_RETRIEVAL_DURATION = Histogram(
    "agent_rag_retrieval_duration_seconds",
    "RAG retrieval duration in seconds",
    buckets=[0.01, 0.05, 0.1, 0.5, 1.0, 5.0],
)

RAG_RETRIEVED_DOCS = Histogram(
    "agent_rag_retrieved_docs",
    "Number of documents retrieved per RAG query",
    buckets=[1, 2, 3, 5, 10, 20],
)

SERVICE_INFO = Info("agent_service", "Agent service information")


# ---------------------------------------------------------------------------
# High-level metrics recorder
# ---------------------------------------------------------------------------

class AgentMetrics:
    """Convenience class for recording agent metrics."""

    def __init__(self, service_name: str = "agent-service", version: str = "1.0.0") -> None:
        SERVICE_INFO.info({"service_name": service_name, "version": version})

    @contextmanager
    def track_request(self, agent_name: str) -> Generator[None, None, None]:
        """Context manager to track a full agent request."""
        start = time.perf_counter()
        try:
            yield
            REQUEST_COUNT.labels(agent_name=agent_name, status="success").inc()
        except Exception as e:
            REQUEST_COUNT.labels(agent_name=agent_name, status="error").inc()
            ERROR_COUNT.labels(agent_name=agent_name, error_type=type(e).__name__).inc()
            raise
        finally:
            REQUEST_DURATION.labels(agent_name=agent_name).observe(
                time.perf_counter() - start
            )

    @contextmanager
    def track_llm_call(self, model: str) -> Generator[None, None, None]:
        """Track an LLM API call duration."""
        start = time.perf_counter()
        try:
            yield
        finally:
            LLM_CALL_DURATION.labels(model=model).observe(time.perf_counter() - start)

    def record_tokens(self, model: str, prompt_tokens: int, completion_tokens: int) -> None:
        """Record token usage for an LLM call."""
        LLM_TOKENS.labels(model=model, token_type="prompt").inc(prompt_tokens)
        LLM_TOKENS.labels(model=model, token_type="completion").inc(completion_tokens)

    @contextmanager
    def track_tool_call(self, tool_name: str) -> Generator[None, None, None]:
        """Track a tool execution."""
        start = time.perf_counter()
        status = "success"
        try:
            yield
        except Exception:
            status = "error"
            raise
        finally:
            TOOL_CALLS.labels(tool_name=tool_name, status=status).inc()
            TOOL_DURATION.labels(tool_name=tool_name).observe(time.perf_counter() - start)

    def session_started(self, agent_name: str) -> None:
        ACTIVE_SESSIONS.labels(agent_name=agent_name).inc()

    def session_ended(self, agent_name: str) -> None:
        ACTIVE_SESSIONS.labels(agent_name=agent_name).dec()

    def update_memory_count(self, memory_type: str, count: int) -> None:
        MEMORY_USAGE.labels(memory_type=memory_type).set(count)

    @contextmanager
    def track_rag_retrieval(self) -> Generator[None, None, None]:
        """Track a RAG retrieval operation."""
        start = time.perf_counter()
        try:
            yield
        finally:
            RAG_RETRIEVAL_DURATION.observe(time.perf_counter() - start)


def get_metrics_text() -> bytes:
    """Get Prometheus metrics in text format."""
    return generate_latest(REGISTRY)


def start_metrics_server(port: int = 8001) -> None:
    """Start the Prometheus metrics HTTP server."""
    start_http_server(port)
    print(f"Prometheus metrics available at http://localhost:{port}/metrics")


if __name__ == "__main__":
    metrics = AgentMetrics(service_name="demo-agent", version="1.0.0")

    # Simulate agent activity
    with metrics.track_request("ResearchAgent"):
        with metrics.track_llm_call("gpt-4o-mini"):
            time.sleep(0.01)
        metrics.record_tokens("gpt-4o-mini", 512, 256)
        with metrics.track_tool_call("web_search"):
            time.sleep(0.005)

    metrics.session_started("ResearchAgent")
    metrics.update_memory_count("episodic", 42)

    print("Metrics snapshot:")
    print(get_metrics_text().decode()[:1000])
