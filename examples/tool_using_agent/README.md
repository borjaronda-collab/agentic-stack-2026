# Tool-Using Agent

An OpenAI-based agent that uses multiple tools to answer user queries. Demonstrates the tool-calling loop pattern.

## Tools Available

| Tool | Description |
|------|-------------|
| `calculator` | Evaluate math expressions (supports `sqrt`, `pi`, trig, etc.) |
| `get_weather` | Get current weather for major cities |
| `convert_units` | Convert between distance, weight, temperature, volume |
| `get_current_time` | Get current date and time |

## Quick Start

```bash
export OPENAI_API_KEY=sk-...
python agent.py
```

## Example Queries

```
"What is the square root of 144 plus the area of a circle with radius 7?"
"What's the weather like in Tokyo right now?"
"Convert 100 miles to kilometers"
"If I drive 250 km at 80 km/h, how long will the trip take?"
```

## Adding Custom Tools

```python
def my_custom_tool(param: str) -> dict:
    return {"result": "..."}

# Add to TOOL_FUNCTIONS
TOOL_FUNCTIONS["my_custom_tool"] = my_custom_tool

# Add OpenAI schema to TOOLS list
TOOLS.append({
    "type": "function",
    "function": {
        "name": "my_custom_tool",
        "description": "...",
        "parameters": {
            "type": "object",
            "properties": {"param": {"type": "string"}},
            "required": ["param"],
        },
    },
})
```

## Tool Calling Loop

```
User Query
    │
    ▼
LLM (decides to call tools)
    │
    ├──▶ Tool Call 1 ──▶ Result 1
    │                        │
    ├──▶ Tool Call 2 ──▶ Result 2
    │                        │
    └────────────────────────┘
                │
    LLM synthesizes results
                │
            Final Answer
```
