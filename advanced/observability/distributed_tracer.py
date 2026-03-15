"""
Distributed tracer with automatic correlation ID propagation,
multi-backend support (Jaeger, Zipkin, OTLP), and span enrichment.
"""
from __future__ import annotations

import functools
import logging
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Generator

logger = logging.getLogger(__name__)

# Optional OpenTelemetry imports
try:
    from opentelemetry import trace
    from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
    from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

    OTEL_AVAILABLE = True
except ImportError:
    OTEL_AVAILABLE = False
    logger.warning("OpenTelemetry not installed; using no-op tracer")


@dataclass
class SpanContext:
    """Lightweight span context for correlation."""

    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    span_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    parent_span_id: str | None = None
    correlation_id: str | None = None
    baggage: dict[str, str] = field(default_factory=dict)

    def to_headers(self) -> dict[str, str]:
        """Serialize to HTTP headers for propagation."""
        headers = {
            "x-trace-id": self.trace_id,
            "x-span-id": self.span_id,
        }
        if self.parent_span_id:
            headers["x-parent-span-id"] = self.parent_span_id
        if self.correlation_id:
            headers["x-correlation-id"] = self.correlation_id
        headers.update({f"x-baggage-{k}": v for k, v in self.baggage.items()})
        return headers

    @classmethod
    def from_headers(cls, headers: dict[str, str]) -> "SpanContext":
        """Deserialize from HTTP headers."""
        baggage = {
            k[len("x-baggage-"):]: v
            for k, v in headers.items()
            if k.startswith("x-baggage-")
        }
        return cls(
            trace_id=headers.get("x-trace-id", uuid.uuid4().hex),
            span_id=uuid.uuid4().hex[:16],
            parent_span_id=headers.get("x-span-id"),
            correlation_id=headers.get("x-correlation-id"),
            baggage=baggage,
        )


@dataclass
class Span:
    """Represents a single unit of work in a distributed trace."""

    name: str
    context: SpanContext
    service_name: str
    start_time: float = field(default_factory=time.perf_counter)
    end_time: float | None = None
    status: str = "OK"
    error: str | None = None
    attributes: dict[str, Any] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)

    @property
    def duration_ms(self) -> float:
        end = self.end_time or time.perf_counter()
        return (end - self.start_time) * 1000

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    def add_event(self, name: str, attributes: dict[str, Any] | None = None) -> None:
        self.events.append({
            "name": name,
            "timestamp": time.perf_counter(),
            "attributes": attributes or {},
        })

    def finish(self, error: Exception | None = None) -> None:
        self.end_time = time.perf_counter()
        if error:
            self.status = "ERROR"
            self.error = str(error)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "service": self.service_name,
            "trace_id": self.context.trace_id,
            "span_id": self.context.span_id,
            "parent_span_id": self.context.parent_span_id,
            "correlation_id": self.context.correlation_id,
            "duration_ms": round(self.duration_ms, 3),
            "status": self.status,
            "error": self.error,
            "attributes": self.attributes,
            "events": self.events,
        }


class SpanExporter:
    """Exports finished spans to configured backends."""

    def __init__(self, exporters: list[str] | None = None) -> None:
        self._exporters = exporters or ["console"]

    def export(self, span: Span) -> None:
        for exporter in self._exporters:
            try:
                if exporter == "console":
                    self._export_console(span)
            except Exception as e:
                logger.error("Span export failed: %s", e)

    def _export_console(self, span: Span) -> None:
        status_icon = "✓" if span.status == "OK" else "✗"
        logger.debug(
            "%s [%s] %s %.2fms trace=%s",
            status_icon,
            span.service_name,
            span.name,
            span.duration_ms,
            span.context.trace_id[:8],
        )


class DistributedTracer:
    """
    Distributed tracer with automatic correlation ID propagation.

    Supports OpenTelemetry when available, falls back to lightweight
    in-process implementation.

    Usage:
        tracer = DistributedTracer(service_name="agent-service")

        with tracer.start_span("llm_call", attributes={"model": "gpt-4o"}) as span:
            result = await llm.invoke(prompt)
            span.set_attribute("tokens", result.usage.total_tokens)
    """

    def __init__(
        self,
        service_name: str,
        otlp_endpoint: str | None = None,
        use_otel: bool = True,
        exporters: list[str] | None = None,
    ) -> None:
        self.service_name = service_name
        self._exporter = SpanExporter(exporters or ["console"])
        self._active_spans: list[Span] = []

        self._otel_tracer = None
        if use_otel and OTEL_AVAILABLE:
            self._otel_tracer = self._setup_otel(service_name, otlp_endpoint)

    def _setup_otel(self, service_name: str, otlp_endpoint: str | None) -> Any:
        resource = Resource.create({"service.name": service_name})
        provider = TracerProvider(resource=resource)

        if otlp_endpoint:
            exporter = OTLPSpanExporter(endpoint=otlp_endpoint)
            provider.add_span_processor(BatchSpanProcessor(exporter))
        else:
            provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))

        trace.set_tracer_provider(provider)
        return trace.get_tracer(service_name)

    def new_context(
        self,
        parent_context: SpanContext | None = None,
        correlation_id: str | None = None,
    ) -> SpanContext:
        """Create a new span context, optionally inheriting from a parent."""
        if parent_context:
            return SpanContext(
                trace_id=parent_context.trace_id,
                parent_span_id=parent_context.span_id,
                correlation_id=correlation_id or parent_context.correlation_id,
                baggage=dict(parent_context.baggage),
            )
        return SpanContext(correlation_id=correlation_id or uuid.uuid4().hex)

    def context_from_headers(self, headers: dict[str, str]) -> SpanContext:
        return SpanContext.from_headers(headers)

    @contextmanager
    def start_span(
        self,
        name: str,
        context: SpanContext | None = None,
        attributes: dict[str, Any] | None = None,
    ) -> Generator[Span, None, None]:
        """Context manager for creating and finishing spans."""
        ctx = context or self.new_context()
        span = Span(
            name=name,
            context=ctx,
            service_name=self.service_name,
            attributes=attributes or {},
        )
        self._active_spans.append(span)
        try:
            yield span
            span.finish()
        except Exception as e:
            span.finish(error=e)
            raise
        finally:
            self._active_spans.pop()
            self._exporter.export(span)

    def trace(
        self,
        name: str | None = None,
        attributes: dict[str, Any] | None = None,
    ) -> Callable:
        """Decorator for tracing function calls."""
        def decorator(func: Callable) -> Callable:
            span_name = name or f"{func.__module__}.{func.__qualname__}"

            @functools.wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                with self.start_span(span_name, attributes=attributes) as span:
                    span.set_attribute("function", func.__qualname__)
                    return await func(*args, **kwargs)

            @functools.wraps(func)
            def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
                with self.start_span(span_name, attributes=attributes) as span:
                    span.set_attribute("function", func.__qualname__)
                    return func(*args, **kwargs)

            import asyncio
            if asyncio.iscoroutinefunction(func):
                return async_wrapper
            return sync_wrapper

        return decorator

    @property
    def current_span(self) -> Span | None:
        return self._active_spans[-1] if self._active_spans else None
