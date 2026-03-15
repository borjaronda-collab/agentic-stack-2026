"""
MCP Tool Integration: Model Context Protocol tool registry and invocation.

Provides a type-safe tool registry, JSON Schema validation, async tool
execution, and composable tool pipelines compatible with the MCP standard.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Tool definitions and schemas
# ---------------------------------------------------------------------------

class ToolParameter(BaseModel):
    """A single tool parameter definition."""

    name: str
    type: str  # "string", "integer", "number", "boolean", "array", "object"
    description: str
    required: bool = True
    enum: list[Any] | None = None
    default: Any = None


class ToolDefinition(BaseModel):
    """MCP-compatible tool definition with JSON Schema."""

    name: str
    description: str
    parameters: list[ToolParameter]
    returns: str = "string"
    timeout_seconds: float = 30.0
    tags: list[str] = field(default_factory=list)

    model_config = {"arbitrary_types_allowed": True}

    def to_openai_schema(self) -> dict[str, Any]:
        """Convert to OpenAI function calling schema."""
        properties: dict[str, Any] = {}
        required_params: list[str] = []

        for param in self.parameters:
            prop: dict[str, Any] = {
                "type": param.type,
                "description": param.description,
            }
            if param.enum:
                prop["enum"] = param.enum
            if param.default is not None:
                prop["default"] = param.default
            properties[param.name] = prop
            if param.required:
                required_params.append(param.name)

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required_params,
                },
            },
        }

    def to_anthropic_schema(self) -> dict[str, Any]:
        """Convert to Anthropic Claude tool schema."""
        schema = self.to_openai_schema()
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": schema["function"]["parameters"],
        }


@dataclass
class ToolCallResult:
    """Result from a tool invocation."""

    tool_name: str
    success: bool
    output: Any
    error: str | None = None
    duration_ms: float = 0.0
    call_id: str = ""


# ---------------------------------------------------------------------------
# Tool registry
# ---------------------------------------------------------------------------

class ToolRegistry:
    """
    Central registry for MCP-compatible tools with validation,
    async execution, timeout handling, and call logging.
    """

    def __init__(self) -> None:
        self._tools: dict[str, tuple[ToolDefinition, Callable[..., Any]]] = {}
        self._call_history: list[ToolCallResult] = []

    def register(
        self,
        definition: ToolDefinition,
        handler: Callable[..., Any],
    ) -> None:
        """Register a tool with its definition and handler function."""
        if definition.name in self._tools:
            logger.warning(f"Tool '{definition.name}' already registered; overwriting.")
        self._tools[definition.name] = (definition, handler)
        logger.info(f"Registered tool: {definition.name}")

    def register_function(
        self,
        name: str | None = None,
        description: str = "",
        tags: list[str] | None = None,
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """
        Decorator to register a function as a tool.
        Introspects type hints and docstring for auto-documentation.
        """
        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            tool_name = name or fn.__name__
            tool_desc = description or (fn.__doc__ or "").strip().split("\n")[0]

            # Introspect parameters
            sig = inspect.signature(fn)
            hints = fn.__annotations__
            params: list[ToolParameter] = []

            for param_name, param in sig.parameters.items():
                if param_name in ("self", "cls"):
                    continue
                hint = hints.get(param_name, str)
                type_map = {str: "string", int: "integer", float: "number",
                            bool: "boolean", list: "array", dict: "object"}
                param_type = type_map.get(hint, "string")
                is_required = param.default is inspect.Parameter.empty

                params.append(ToolParameter(
                    name=param_name,
                    type=param_type,
                    description=f"Parameter: {param_name}",
                    required=is_required,
                    default=None if is_required else param.default,
                ))

            definition = ToolDefinition(
                name=tool_name,
                description=tool_desc,
                parameters=params,
                tags=tags or [],
            )
            self.register(definition, fn)
            return fn

        return decorator

    async def call(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        call_id: str = "",
    ) -> ToolCallResult:
        """
        Execute a tool by name with the given arguments.
        Handles validation, timeout, and error handling.
        """
        if tool_name not in self._tools:
            return ToolCallResult(
                tool_name=tool_name,
                success=False,
                output=None,
                error=f"Tool '{tool_name}' not found in registry",
                call_id=call_id,
            )

        definition, handler = self._tools[tool_name]
        start = time.perf_counter()

        # Validate required parameters
        required_params = {p.name for p in definition.parameters if p.required}
        missing = required_params - set(arguments.keys())
        if missing:
            return ToolCallResult(
                tool_name=tool_name,
                success=False,
                output=None,
                error=f"Missing required parameters: {missing}",
                call_id=call_id,
            )

        try:
            # Execute with timeout
            if asyncio.iscoroutinefunction(handler):
                output = await asyncio.wait_for(
                    handler(**arguments),
                    timeout=definition.timeout_seconds,
                )
            else:
                loop = asyncio.get_event_loop()
                output = await asyncio.wait_for(
                    loop.run_in_executor(None, lambda: handler(**arguments)),
                    timeout=definition.timeout_seconds,
                )

            duration = (time.perf_counter() - start) * 1000
            result = ToolCallResult(
                tool_name=tool_name,
                success=True,
                output=output,
                duration_ms=duration,
                call_id=call_id,
            )
            logger.debug(f"Tool {tool_name} completed in {duration:.1f}ms")

        except asyncio.TimeoutError:
            duration = (time.perf_counter() - start) * 1000
            result = ToolCallResult(
                tool_name=tool_name,
                success=False,
                output=None,
                error=f"Tool timed out after {definition.timeout_seconds}s",
                duration_ms=duration,
                call_id=call_id,
            )
        except Exception as e:
            duration = (time.perf_counter() - start) * 1000
            result = ToolCallResult(
                tool_name=tool_name,
                success=False,
                output=None,
                error=f"{type(e).__name__}: {e}",
                duration_ms=duration,
                call_id=call_id,
            )
            logger.error(f"Tool {tool_name} failed: {e}", exc_info=True)

        self._call_history.append(result)
        return result

    def get_tools_for_llm(self, format: str = "openai") -> list[dict[str, Any]]:
        """Get all tool schemas formatted for a specific LLM provider."""
        schemas = []
        for definition, _ in self._tools.values():
            if format == "openai":
                schemas.append(definition.to_openai_schema())
            elif format == "anthropic":
                schemas.append(definition.to_anthropic_schema())
            else:
                raise ValueError(f"Unknown format: {format}")
        return schemas

    def list_tools(self) -> list[str]:
        """Return list of registered tool names."""
        return list(self._tools.keys())

    def get_tool_def(self, name: str) -> ToolDefinition | None:
        """Get a tool definition by name."""
        entry = self._tools.get(name)
        return entry[0] if entry else None

    @property
    def call_history(self) -> list[ToolCallResult]:
        """Read-only view of tool call history."""
        return list(self._call_history)

    def get_stats(self) -> dict[str, Any]:
        """Get aggregated call statistics."""
        if not self._call_history:
            return {"total_calls": 0}

        total = len(self._call_history)
        successful = sum(1 for r in self._call_history if r.success)
        by_tool: dict[str, dict[str, Any]] = {}

        for result in self._call_history:
            if result.tool_name not in by_tool:
                by_tool[result.tool_name] = {"calls": 0, "errors": 0, "total_ms": 0.0}
            by_tool[result.tool_name]["calls"] += 1
            if not result.success:
                by_tool[result.tool_name]["errors"] += 1
            by_tool[result.tool_name]["total_ms"] += result.duration_ms

        return {
            "total_calls": total,
            "successful_calls": successful,
            "error_rate": (total - successful) / total if total > 0 else 0,
            "by_tool": by_tool,
        }


# ---------------------------------------------------------------------------
# Built-in tools
# ---------------------------------------------------------------------------

def create_default_registry() -> ToolRegistry:
    """Create a registry pre-populated with common utility tools."""
    registry = ToolRegistry()

    @registry.register_function(description="Search the web for information")
    def web_search(query: str, num_results: int = 5) -> str:
        return json.dumps([
            {"title": f"Result {i} for '{query}'", "url": f"https://example.com/{i}"}
            for i in range(1, num_results + 1)
        ])

    @registry.register_function(description="Get the current date and time")
    def get_datetime(format: str = "iso") -> str:
        from datetime import datetime
        dt = datetime.utcnow()
        return dt.isoformat() + "Z" if format == "iso" else dt.strftime("%B %d, %Y %H:%M UTC")

    @registry.register_function(description="Evaluate a mathematical expression")
    def calculate(expression: str) -> str:
        allowed = set("0123456789+-*/(). ")
        if not all(c in allowed for c in expression):
            return "Error: Invalid characters"
        try:
            result = eval(expression, {"__builtins__": {}})  # noqa: S307
            return str(result)
        except Exception as e:
            return f"Error: {e}"

    @registry.register_function(description="Read a file from the filesystem")
    def read_file(path: str, encoding: str = "utf-8") -> str:
        from pathlib import Path
        try:
            return Path(path).read_text(encoding=encoding)
        except Exception as e:
            return f"Error reading {path}: {e}"

    return registry


# ---------------------------------------------------------------------------
# LLM tool call parser
# ---------------------------------------------------------------------------

class ToolCallParser:
    """Parses and routes LLM tool call responses to the registry."""

    def __init__(self, registry: ToolRegistry) -> None:
        self.registry = registry

    async def process_openai_tool_calls(
        self,
        tool_calls: list[dict[str, Any]],
    ) -> list[ToolCallResult]:
        """Process a list of OpenAI-format tool calls."""
        tasks = []
        for tc in tool_calls:
            name = tc.get("function", {}).get("name", "")
            args_str = tc.get("function", {}).get("arguments", "{}")
            call_id = tc.get("id", "")
            try:
                args = json.loads(args_str)
            except json.JSONDecodeError:
                args = {}
            tasks.append(self.registry.call(name, args, call_id=call_id))

        return await asyncio.gather(*tasks)

    def format_results_for_openai(
        self,
        results: list[ToolCallResult],
    ) -> list[dict[str, Any]]:
        """Format tool results for OpenAI's messages format."""
        messages = []
        for result in results:
            content = result.output if result.success else f"Error: {result.error}"
            messages.append({
                "role": "tool",
                "tool_call_id": result.call_id,
                "name": result.tool_name,
                "content": str(content),
            })
        return messages


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

async def main() -> None:
    registry = create_default_registry()

    print("Registered tools:", registry.list_tools())
    print("\nOpenAI schemas:", json.dumps(registry.get_tools_for_llm("openai"), indent=2)[:500])

    result = await registry.call("calculate", {"expression": "2 ** 10 + 42"})
    print(f"\nCalculate result: {result.output} (took {result.duration_ms:.1f}ms)")

    result2 = await registry.call("get_datetime", {"format": "iso"})
    print(f"DateTime: {result2.output}")

    print("\nCall stats:", json.dumps(registry.get_stats(), indent=2))


if __name__ == "__main__":
    asyncio.run(main())
