"""
Unit Tests for Agent Tools

Tests for tool execution, validation, error handling, and the MCP
tool registry using the capabilities/mcp/tool_integration module.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from capabilities.mcp.tool_integration import (
    ToolCallResult,
    ToolDefinition,
    ToolParameter,
    ToolRegistry,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def basic_tool_def() -> ToolDefinition:
    """A simple tool definition for testing."""
    return ToolDefinition(
        name="echo",
        description="Echo back the input text",
        parameters=[
            ToolParameter(name="text", type="string", description="Text to echo", required=True),
        ],
    )


@pytest.fixture
def calculator_tool_def() -> ToolDefinition:
    """Calculator tool definition."""
    return ToolDefinition(
        name="calculate",
        description="Evaluate a math expression",
        parameters=[
            ToolParameter(name="expression", type="string", description="Math expression", required=True),
        ],
        timeout_seconds=5.0,
    )


@pytest.fixture
def populated_registry() -> ToolRegistry:
    """A registry pre-populated with test tools."""
    registry = ToolRegistry()

    def echo(text: str) -> str:
        return f"Echo: {text}"

    def calculate(expression: str) -> str:
        allowed = set("0123456789+-*/(). ")
        if not all(c in allowed for c in expression):
            return "Error: invalid expression"
        result = eval(expression, {"__builtins__": {}})  # noqa: S307
        return str(result)

    async def async_search(query: str) -> str:
        await asyncio.sleep(0)  # Simulate async work
        return f"Results for: {query}"

    def slow_tool(delay: float) -> str:
        import time
        time.sleep(delay)
        return "Done"

    registry.register(
        ToolDefinition(
            name="echo",
            description="Echo input",
            parameters=[ToolParameter(name="text", type="string", description="Text", required=True)],
        ),
        echo,
    )
    registry.register(
        ToolDefinition(
            name="calculate",
            description="Math",
            parameters=[ToolParameter(name="expression", type="string", description="Expression", required=True)],
        ),
        calculate,
    )
    registry.register(
        ToolDefinition(
            name="async_search",
            description="Async search",
            parameters=[ToolParameter(name="query", type="string", description="Query", required=True)],
        ),
        async_search,
    )
    registry.register(
        ToolDefinition(
            name="slow_tool",
            description="Slow tool",
            parameters=[ToolParameter(name="delay", type="number", description="Delay seconds", required=True)],
            timeout_seconds=0.1,
        ),
        slow_tool,
    )

    return registry


# ---------------------------------------------------------------------------
# ToolDefinition tests
# ---------------------------------------------------------------------------

class TestToolDefinition:
    """Tests for ToolDefinition schema generation."""

    def test_openai_schema_has_required_fields(self, basic_tool_def: ToolDefinition) -> None:
        schema = basic_tool_def.to_openai_schema()
        assert schema["type"] == "function"
        assert "function" in schema
        assert schema["function"]["name"] == "echo"
        assert "parameters" in schema["function"]

    def test_openai_schema_includes_required_params(self, basic_tool_def: ToolDefinition) -> None:
        schema = basic_tool_def.to_openai_schema()
        required = schema["function"]["parameters"].get("required", [])
        assert "text" in required

    def test_openai_schema_excludes_optional_params_from_required(self) -> None:
        tool = ToolDefinition(
            name="greet",
            description="Greet someone",
            parameters=[
                ToolParameter(name="name", type="string", description="Name", required=True),
                ToolParameter(name="greeting", type="string", description="Greeting", required=False, default="Hello"),
            ],
        )
        schema = tool.to_openai_schema()
        required = schema["function"]["parameters"].get("required", [])
        assert "name" in required
        assert "greeting" not in required

    def test_anthropic_schema_format(self, basic_tool_def: ToolDefinition) -> None:
        schema = basic_tool_def.to_anthropic_schema()
        assert "name" in schema
        assert "description" in schema
        assert "input_schema" in schema
        assert schema["name"] == "echo"

    def test_enum_parameter_in_schema(self) -> None:
        tool = ToolDefinition(
            name="format",
            description="Format text",
            parameters=[
                ToolParameter(
                    name="style",
                    type="string",
                    description="Output style",
                    enum=["json", "yaml", "text"],
                )
            ],
        )
        schema = tool.to_openai_schema()
        props = schema["function"]["parameters"]["properties"]
        assert "enum" in props["style"]
        assert props["style"]["enum"] == ["json", "yaml", "text"]


# ---------------------------------------------------------------------------
# ToolRegistry tests
# ---------------------------------------------------------------------------

class TestToolRegistry:
    """Tests for the ToolRegistry."""

    def test_register_and_list_tools(self, populated_registry: ToolRegistry) -> None:
        tools = populated_registry.list_tools()
        assert "echo" in tools
        assert "calculate" in tools
        assert len(tools) >= 2

    def test_get_tool_def_returns_definition(self, populated_registry: ToolRegistry) -> None:
        defn = populated_registry.get_tool_def("echo")
        assert defn is not None
        assert defn.name == "echo"
        assert defn.description == "Echo input"

    def test_get_nonexistent_tool_returns_none(self, populated_registry: ToolRegistry) -> None:
        assert populated_registry.get_tool_def("nonexistent") is None

    def test_get_tools_for_openai(self, populated_registry: ToolRegistry) -> None:
        schemas = populated_registry.get_tools_for_llm("openai")
        assert len(schemas) >= 2
        for schema in schemas:
            assert schema["type"] == "function"

    def test_get_tools_for_anthropic(self, populated_registry: ToolRegistry) -> None:
        schemas = populated_registry.get_tools_for_llm("anthropic")
        assert len(schemas) >= 2
        for schema in schemas:
            assert "input_schema" in schema

    def test_invalid_format_raises_error(self, populated_registry: ToolRegistry) -> None:
        with pytest.raises(ValueError):
            populated_registry.get_tools_for_llm("unsupported_format")

    @pytest.mark.asyncio
    async def test_call_sync_tool(self, populated_registry: ToolRegistry) -> None:
        result = await populated_registry.call("echo", {"text": "hello"})
        assert result.success is True
        assert result.output == "Echo: hello"

    @pytest.mark.asyncio
    async def test_call_async_tool(self, populated_registry: ToolRegistry) -> None:
        result = await populated_registry.call("async_search", {"query": "AI agents"})
        assert result.success is True
        assert "AI agents" in str(result.output)

    @pytest.mark.asyncio
    async def test_call_nonexistent_tool_fails_gracefully(self, populated_registry: ToolRegistry) -> None:
        result = await populated_registry.call("nonexistent_tool", {})
        assert result.success is False
        assert "not found" in result.error.lower()

    @pytest.mark.asyncio
    async def test_call_with_missing_required_param(self, populated_registry: ToolRegistry) -> None:
        result = await populated_registry.call("echo", {})  # Missing 'text'
        assert result.success is False
        assert "missing" in result.error.lower()

    @pytest.mark.asyncio
    async def test_call_records_duration(self, populated_registry: ToolRegistry) -> None:
        result = await populated_registry.call("echo", {"text": "timing test"})
        assert result.success is True
        assert result.duration_ms >= 0

    @pytest.mark.asyncio
    async def test_call_tool_timeout(self, populated_registry: ToolRegistry) -> None:
        result = await populated_registry.call("slow_tool", {"delay": 10.0})
        assert result.success is False
        assert "timed out" in result.error.lower()

    @pytest.mark.asyncio
    async def test_call_history_is_recorded(self, populated_registry: ToolRegistry) -> None:
        initial_count = len(populated_registry.call_history)
        await populated_registry.call("echo", {"text": "record me"})
        await populated_registry.call("calculate", {"expression": "1+1"})
        assert len(populated_registry.call_history) == initial_count + 2

    @pytest.mark.asyncio
    async def test_get_stats_returns_correct_counts(self, populated_registry: ToolRegistry) -> None:
        await populated_registry.call("echo", {"text": "a"})
        await populated_registry.call("echo", {"text": "b"})
        await populated_registry.call("nonexistent", {})  # Will fail
        stats = populated_registry.get_stats()
        assert stats["total_calls"] >= 3
        assert stats["error_rate"] > 0

    @pytest.mark.asyncio
    async def test_calculator_correct_results(self, populated_registry: ToolRegistry) -> None:
        test_cases = [
            ("2+2", "4"),
            ("10*5", "50"),
            ("100/4", "25.0"),
        ]
        for expression, expected in test_cases:
            result = await populated_registry.call("calculate", {"expression": expression})
            assert result.success is True, f"Failed for {expression}"
            assert str(result.output) == expected, f"Expected {expected}, got {result.output}"

    @pytest.mark.asyncio
    async def test_tool_error_captured_in_result(self) -> None:
        registry = ToolRegistry()

        def broken_tool(x: str) -> str:
            raise RuntimeError("Tool is broken!")

        registry.register(
            ToolDefinition(
                name="broken",
                description="Broken tool",
                parameters=[ToolParameter(name="x", type="string", description="x", required=True)],
            ),
            broken_tool,
        )

        result = await registry.call("broken", {"x": "test"})
        assert result.success is False
        assert "RuntimeError" in result.error or "Tool is broken" in result.error


# ---------------------------------------------------------------------------
# ToolCallResult tests
# ---------------------------------------------------------------------------

class TestToolCallResult:
    """Tests for ToolCallResult data class."""

    def test_successful_result_attributes(self) -> None:
        result = ToolCallResult(
            tool_name="search",
            success=True,
            output={"results": [1, 2, 3]},
            duration_ms=45.2,
            call_id="call_123",
        )
        assert result.success is True
        assert result.error is None
        assert result.duration_ms == 45.2
        assert result.call_id == "call_123"

    def test_failed_result_has_error(self) -> None:
        result = ToolCallResult(
            tool_name="search",
            success=False,
            output=None,
            error="Connection timeout",
        )
        assert result.success is False
        assert result.error == "Connection timeout"
        assert result.output is None


# ---------------------------------------------------------------------------
# Register function decorator tests
# ---------------------------------------------------------------------------

class TestRegisterFunctionDecorator:
    """Tests for the @register_function decorator."""

    def test_decorator_registers_function(self) -> None:
        registry = ToolRegistry()

        @registry.register_function(name="test_fn", description="A test function")
        def my_function(x: str, y: int = 5) -> str:
            return f"{x}: {y}"

        assert "test_fn" in registry.list_tools()

    def test_decorator_infers_name_from_function(self) -> None:
        registry = ToolRegistry()

        @registry.register_function()
        def my_special_tool(query: str) -> str:
            """Search for something."""
            return f"Result for {query}"

        assert "my_special_tool" in registry.list_tools()

    @pytest.mark.asyncio
    async def test_decorated_function_is_callable(self) -> None:
        registry = ToolRegistry()

        @registry.register_function(name="add_numbers")
        def add(a: int, b: int) -> str:
            return str(a + b)

        result = await registry.call("add_numbers", {"a": 3, "b": 4})
        assert result.success is True
        assert result.output == "7"
