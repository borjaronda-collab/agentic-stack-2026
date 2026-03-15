"""
OpenTelemetry Metrics: Agent metrics using OTEL Metrics API.
"""

from __future__ import annotations

import time
from opentelemetry import metrics
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import ConsoleMetricExporter, PeriodicExportingMetricReader


def configure_otel_metrics(
    service_name: str = "agent-service",
    export_interval_ms: int = 10000,
) -> MeterProvider:
    """Configure OpenTelemetry metrics provider."""
    exporter = ConsoleMetricExporter()
    reader = PeriodicExportingMetricReader(exporter, export_interval_millis=export_interval_ms)
    provider = MeterProvider(metric_readers=[reader])
    metrics.set_meter_provider(provider)
    return provider


def get_meter(name: str) -> metrics.Meter:
    return metrics.get_meter(name)


class OTELAgentMetrics:
    """OTEL-based metrics for agent monitoring."""

    def __init__(self, service_name: str = "agent-service") -> None:
        self._meter = get_meter(service_name)
        self._request_counter = self._meter.create_counter(
            "agent.requests", unit="1", description="Total agent requests"
        )
        self._request_duration = self._meter.create_histogram(
            "agent.request.duration", unit="ms", description="Agent request duration"
        )
        self._token_counter = self._meter.create_counter(
            "agent.tokens", unit="1", description="LLM tokens consumed"
        )
        self._active_sessions = self._meter.create_up_down_counter(
            "agent.active_sessions", unit="1", description="Active agent sessions"
        )

    def record_request(self, agent_name: str, duration_ms: float, success: bool) -> None:
        status = "success" if success else "error"
        self._request_counter.add(1, {"agent": agent_name, "status": status})
        self._request_duration.record(duration_ms, {"agent": agent_name})

    def record_tokens(self, model: str, prompt: int, completion: int) -> None:
        self._token_counter.add(prompt, {"model": model, "type": "prompt"})
        self._token_counter.add(completion, {"model": model, "type": "completion"})

    def session_delta(self, agent_name: str, delta: int) -> None:
        self._active_sessions.add(delta, {"agent": agent_name})


if __name__ == "__main__":
    configure_otel_metrics(service_name="demo", export_interval_ms=1000)
    m = OTELAgentMetrics("demo")
    m.record_request("ResearchAgent", 342.5, success=True)
    m.record_tokens("gpt-4o-mini", 512, 256)
    m.session_delta("ResearchAgent", 1)
    time.sleep(1.5)
    print("OTEL metrics recorded.")
