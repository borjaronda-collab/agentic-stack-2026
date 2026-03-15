"""
OpenTelemetry Tracer: Distributed tracing for AI agent operations.

Provides trace spans for agent requests, LLM calls, tool executions,
and cross-service propagation using OpenTelemetry.
"""

from __future__ import annotations

import functools
import time
from contextlib import contextmanager
from typing import Any, Callable, Generator

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
from opentelemetry.trace import Span, Status, StatusCode


def configure_tracing(
    service_name: str = "agent-service",
    service_version: str = "1.0.0",
    otlp_endpoint: str | None = None,
    console_export: bool = False,
) -> TracerProvider:
    """Configure OpenTelemetry tracing."""
    resource = Resource.create({
        "service.name": service_name,
        "service.version": service_version,
    })

    provider = TracerProvider(resource=resource)

    if otlp_endpoint:
        exporter = OTLPSpanExporter(endpoint=otlp_endpoint)
        provider.add_span_processor(BatchSpanProcessor(exporter))

    if console_export or not otlp_endpoint:
        provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))

    trace.set_tracer_provider(provider)
    return provider


def get_tracer(name: str) -> trace.Tracer:
    """Get a tracer instance."""
    return trace.get_tracer(name)


class AgentTracer:
    """High-level tracer for agent operations."""

    def __init__(self, service_name: str = "agent-service") -> None:
        self._tracer = get_tracer(service_name)

    @contextmanager
    def agent_span(
        self,
        agent_name: str,
        task: str,
        **attributes: Any,
    ) -> Generator[Span, None, None]:
        """Context manager for tracing an agent execution."""
        with self._tracer.start_as_current_span(
            f"agent.{agent_name}",
            kind=trace.SpanKind.INTERNAL,
        ) as span:
            span.set_attribute("agent.name", agent_name)
            span.set_attribute("agent.task", task[:500])
            for key, value in attributes.items():
                span.set_attribute(f"agent.{key}", str(value))
            try:
                yield span
            except Exception as e:
                span.set_status(Status(StatusCode.ERROR, str(e)))
                span.record_exception(e)
                raise

    @contextmanager
    def llm_span(
        self,
        model: str,
        prompt_tokens: int = 0,
        **attributes: Any,
    ) -> Generator[Span, None, None]:
        """Trace an LLM API call."""
        with self._tracer.start_as_current_span("llm.completion") as span:
            span.set_attribute("llm.model", model)
            span.set_attribute("llm.prompt_tokens", prompt_tokens)
            for key, value in attributes.items():
                span.set_attribute(f"llm.{key}", str(value))
            start = time.perf_counter()
            try:
                yield span
                span.set_attribute("llm.duration_ms", (time.perf_counter() - start) * 1000)
            except Exception as e:
                span.set_status(Status(StatusCode.ERROR, str(e)))
                raise

    @contextmanager
    def tool_span(self, tool_name: str, **args: Any) -> Generator[Span, None, None]:
        """Trace a tool execution."""
        with self._tracer.start_as_current_span(f"tool.{tool_name}") as span:
            span.set_attribute("tool.name", tool_name)
            for key, value in args.items():
                span.set_attribute(f"tool.input.{key}", str(value)[:200])
            start = time.perf_counter()
            try:
                yield span
                span.set_attribute("tool.duration_ms", (time.perf_counter() - start) * 1000)
                span.set_status(Status(StatusCode.OK))
            except Exception as e:
                span.set_status(Status(StatusCode.ERROR, str(e)))
                raise

    def trace_function(self, span_name: str | None = None) -> Callable[..., Any]:
        """Decorator to trace a function automatically."""
        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            name = span_name or fn.__qualname__

            @functools.wraps(fn)
            def wrapper(*args: Any, **kwargs: Any) -> Any:
                with self._tracer.start_as_current_span(name):
                    return fn(*args, **kwargs)

            return wrapper
        return decorator


if __name__ == "__main__":
    configure_tracing(service_name="demo-agent", console_export=True)
    tracer = AgentTracer("demo")

    with tracer.agent_span("ResearchAgent", "Research AI trends") as span:
        span.set_attribute("agent.iteration", 1)
        with tracer.llm_span("gpt-4o-mini", prompt_tokens=256):
            time.sleep(0.01)  # Simulate LLM call
        with tracer.tool_span("web_search", query="AI trends 2025"):
            time.sleep(0.005)  # Simulate tool call

    print("Tracing demo complete.")
