# MCP (Model Context Protocol)

The Model Context Protocol (MCP) is an open standard by Anthropic for connecting AI models to tools, data sources, and services. This module provides MCP tool integration patterns, a tool registry, and tool calling utilities.

## Components

- `tool_integration.py` - MCP tool registry and calling patterns

## Quick Start

```python
from capabilities.mcp.tool_integration import ToolRegistry, ToolDefinition

registry = ToolRegistry()
registry.register(my_tool_def)
result = await registry.call("my_tool", {"param": "value"})
```

## Supported Patterns

- Tool registration and discovery
- JSON Schema validation
- Async tool execution with timeouts
- Error handling and retry logic
- Tool composition and chaining
