"""
Structured Logger: Production logging with structlog, correlation IDs,
and contextual metadata for AI agent systems.
"""

from __future__ import annotations

import logging
import sys
import uuid
from contextvars import ContextVar
from typing import Any

import structlog

# Context variable for correlation ID propagation
correlation_id_var: ContextVar[str] = ContextVar("correlation_id", default="")
session_id_var: ContextVar[str] = ContextVar("session_id", default="")


def configure_logging(
    level: str = "INFO",
    format: str = "json",
    service_name: str = "agent-service",
    version: str = "1.0.0",
) -> None:
    """Configure structlog with JSON output and contextual processors."""

    log_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=log_level,
    )

    processors: list[Any] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        add_service_context(service_name, version),
        add_correlation_id,
    ]

    if format == "json":
        processors.append(structlog.processors.JSONRenderer())
    else:
        processors.append(structlog.dev.ConsoleRenderer(colors=True))

    structlog.configure(
        processors=processors,
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )


def add_service_context(service_name: str, version: str) -> Any:
    """Processor to add service metadata to all log entries."""
    def processor(
        logger: Any, method: str, event_dict: dict[str, Any]
    ) -> dict[str, Any]:
        event_dict["service"] = service_name
        event_dict["version"] = version
        return event_dict
    return processor


def add_correlation_id(logger: Any, method: str, event_dict: dict[str, Any]) -> dict[str, Any]:
    """Processor to add correlation ID from context var."""
    cid = correlation_id_var.get("")
    if cid:
        event_dict["correlation_id"] = cid
    sid = session_id_var.get("")
    if sid:
        event_dict["session_id"] = sid
    return event_dict


def get_logger(name: str) -> Any:
    """Get a structured logger instance."""
    return structlog.get_logger(name)


def new_correlation_id() -> str:
    """Generate and set a new correlation ID in context."""
    cid = str(uuid.uuid4())
    correlation_id_var.set(cid)
    return cid


def set_correlation_id(cid: str) -> None:
    """Set an existing correlation ID in context."""
    correlation_id_var.set(cid)


def set_session_id(sid: str) -> None:
    """Set session ID in context."""
    session_id_var.set(sid)


class AgentLogger:
    """
    High-level logger for agent operations with structured events.
    Wraps structlog with agent-specific convenience methods.
    """

    def __init__(self, name: str) -> None:
        self._log = structlog.get_logger(name)
        self.name = name

    def agent_start(self, agent_name: str, task: str, **extra: Any) -> None:
        self._log.info(
            "agent_started",
            agent_name=agent_name,
            task=task[:200],
            **extra,
        )

    def agent_complete(
        self,
        agent_name: str,
        duration_ms: float,
        success: bool = True,
        **extra: Any,
    ) -> None:
        level = "info" if success else "warning"
        getattr(self._log, level)(
            "agent_completed",
            agent_name=agent_name,
            duration_ms=round(duration_ms, 2),
            success=success,
            **extra,
        )

    def llm_call(
        self,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        duration_ms: float,
        **extra: Any,
    ) -> None:
        self._log.info(
            "llm_call",
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            duration_ms=round(duration_ms, 2),
            **extra,
        )

    def tool_call(
        self,
        tool_name: str,
        duration_ms: float,
        success: bool = True,
        error: str | None = None,
        **extra: Any,
    ) -> None:
        level = "info" if success else "error"
        getattr(self._log, level)(
            "tool_call",
            tool_name=tool_name,
            duration_ms=round(duration_ms, 2),
            success=success,
            **({"error": error} if error else {}),
            **extra,
        )

    def error(self, event: str, error: Exception, **extra: Any) -> None:
        self._log.error(
            event,
            error_type=type(error).__name__,
            error_message=str(error),
            **extra,
        )

    def info(self, event: str, **extra: Any) -> None:
        self._log.info(event, **extra)

    def debug(self, event: str, **extra: Any) -> None:
        self._log.debug(event, **extra)

    def warning(self, event: str, **extra: Any) -> None:
        self._log.warning(event, **extra)


if __name__ == "__main__":
    configure_logging(level="DEBUG", format="console", service_name="demo-agent")
    logger = AgentLogger("demo")

    cid = new_correlation_id()
    set_session_id("sess_abc123")

    logger.agent_start("ResearchAgent", "Research AI frameworks")
    logger.llm_call("gpt-4o-mini", 512, 256, 342.5)
    logger.tool_call("web_search", 123.4, success=True)
    logger.agent_complete("ResearchAgent", 1234.5, success=True)
    print(f"Logged with correlation_id={cid}")
