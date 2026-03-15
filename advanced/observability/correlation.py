"""
Correlation ID middleware and utilities for request tracing.
Provides ASGI/WSGI middleware and context-var based correlation propagation.
"""
from __future__ import annotations

import contextvars
import logging
import uuid
from typing import Any, Awaitable, Callable

logger = logging.getLogger(__name__)

# Context variable for correlation ID — survives async task boundaries
_correlation_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "correlation_id", default=None
)


def get_correlation_id() -> str | None:
    """Get the current request correlation ID."""
    return _correlation_id_var.get()


def set_correlation_id(correlation_id: str) -> contextvars.Token:
    """Set the correlation ID for the current context."""
    return _correlation_id_var.set(correlation_id)


def new_correlation_id() -> str:
    """Generate a new RFC 4122 UUID-based correlation ID."""
    return str(uuid.uuid4())


def require_correlation_id() -> str:
    """Get or generate a correlation ID, setting it if not present."""
    cid = get_correlation_id()
    if cid is None:
        cid = new_correlation_id()
        set_correlation_id(cid)
    return cid


class CorrelationIDFilter(logging.Filter):
    """
    Logging filter that injects the correlation ID into log records.

    Usage:
        handler = logging.StreamHandler()
        handler.addFilter(CorrelationIDFilter())
    """

    def filter(self, record: logging.LogRecord) -> bool:
        record.correlation_id = get_correlation_id() or "none"  # type: ignore[attr-defined]
        return True


class CorrelationMiddleware:
    """
    ASGI middleware that extracts or generates a correlation ID per request
    and propagates it via context vars and response headers.

    Usage with FastAPI/Starlette:
        app.add_middleware(CorrelationMiddleware)

    Usage with raw ASGI:
        app = CorrelationMiddleware(app)
    """

    HEADER_NAME = "x-correlation-id"

    def __init__(self, app: Any, header_name: str = HEADER_NAME) -> None:
        self.app = app
        self.header_name = header_name.lower()

    async def __call__(
        self,
        scope: dict[str, Any],
        receive: Callable[[], Awaitable[dict]],
        send: Callable[[dict], Awaitable[None]],
    ) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return

        # Extract from incoming headers
        headers = dict(scope.get("headers", []))
        incoming_id = headers.get(self.header_name.encode(), b"").decode()
        correlation_id = incoming_id or new_correlation_id()

        token = set_correlation_id(correlation_id)
        logger.debug("Correlation ID set: %s", correlation_id)

        async def send_with_header(message: dict) -> None:
            if message["type"] == "http.response.start":
                headers_list = list(message.get("headers", []))
                headers_list.append(
                    (self.header_name.encode(), correlation_id.encode())
                )
                message = {**message, "headers": headers_list}
            await send(message)

        try:
            await self.app(scope, receive, send_with_header)
        finally:
            _correlation_id_var.reset(token)


def inject_correlation_headers(headers: dict[str, str]) -> dict[str, str]:
    """Inject the current correlation ID into an outgoing headers dict."""
    cid = get_correlation_id()
    if cid:
        headers["x-correlation-id"] = cid
    return headers


def extract_correlation_id(headers: dict[str, str]) -> str | None:
    """Extract correlation ID from incoming headers (case-insensitive)."""
    return (
        headers.get("x-correlation-id")
        or headers.get("X-Correlation-ID")
        or headers.get("X-Correlation-Id")
    )
