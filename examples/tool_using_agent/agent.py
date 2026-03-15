"""
Tool-Using Agent — OpenAI Agents SDK with multiple tool integrations.

Demonstrates an agent with calculator, weather, unit conversion,
and knowledge base tools.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import os
from datetime import datetime
from typing import Any

logger = logging.getLogger(__name__)

try:
    from openai import AsyncOpenAI
    _OPENAI_AVAILABLE = True
except ImportError:
    _OPENAI_AVAILABLE = False
    logger.warning("OpenAI not installed. Run: pip install openai")


# ─── Tool Implementations ────────────────────────────────────────────────────

def calculator(expression: str) -> dict[str, Any]:
    """Evaluate a mathematical expression safely."""
    allowed_names = {
        k: v for k, v in math.__dict__.items() if not k.startswith("_")
    }
    allowed_names.update({"abs": abs, "round": round, "int": int, "float": float})
    try:
        result = eval(expression, {"__builtins__": {}}, allowed_names)  # noqa: S307
        return {"result": result, "expression": expression}
    except Exception as e:
        return {"error": str(e), "expression": expression}


def get_weather(city: str, unit: str = "celsius") -> dict[str, Any]:
    """Get current weather for a city (simulated)."""
    weather_data = {
        "new york": {"temp_c": 22, "condition": "Partly cloudy", "humidity": 65},
        "london": {"temp_c": 18, "condition": "Overcast", "humidity": 80},
        "tokyo": {"temp_c": 28, "condition": "Sunny", "humidity": 70},
        "sydney": {"temp_c": 15, "condition": "Rainy", "humidity": 85},
        "san francisco": {"temp_c": 17, "condition": "Foggy", "humidity": 75},
    }
    key = city.lower()
    if key not in weather_data:
        return {"error": f"Weather data not available for {city}"}
    data = weather_data[key]
    temp = data["temp_c"]
    if unit == "fahrenheit":
        temp = round(temp * 9 / 5 + 32, 1)
    return {
        "city": city,
        "temperature": f"{temp}°{'F' if unit == 'fahrenheit' else 'C'}",
        "condition": data["condition"],
        "humidity": f"{data['humidity']}%",
        "timestamp": datetime.now().isoformat(),
    }


def convert_units(value: float, from_unit: str, to_unit: str) -> dict[str, Any]:
    """Convert between units of measurement."""
    conversions: dict[tuple[str, str], float] = {
        ("km", "miles"): 0.621371,
        ("miles", "km"): 1.60934,
        ("kg", "lbs"): 2.20462,
        ("lbs", "kg"): 0.453592,
        ("meters", "feet"): 3.28084,
        ("feet", "meters"): 0.3048,
        ("liters", "gallons"): 0.264172,
        ("gallons", "liters"): 3.78541,
        ("celsius", "fahrenheit"): None,  # special case
        ("fahrenheit", "celsius"): None,
    }

    key = (from_unit.lower(), to_unit.lower())
    if key == ("celsius", "fahrenheit"):
        result = value * 9 / 5 + 32
    elif key == ("fahrenheit", "celsius"):
        result = (value - 32) * 5 / 9
    elif key in conversions:
        result = value * conversions[key]
    else:
        return {"error": f"Conversion from {from_unit} to {to_unit} not supported"}

    return {
        "input": f"{value} {from_unit}",
        "output": f"{round(result, 4)} {to_unit}",
    }


def get_current_time(timezone: str = "UTC") -> dict[str, Any]:
    """Get the current time."""
    return {
        "time": datetime.now().strftime("%H:%M:%S"),
        "date": datetime.now().strftime("%Y-%m-%d"),
        "timezone": timezone,
        "day_of_week": datetime.now().strftime("%A"),
    }


# ─── Tool Definitions (OpenAI function calling format) ────────────────────────

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate mathematical expressions. Supports standard math operations and functions like sqrt, sin, cos, log, pi, etc.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Math expression to evaluate, e.g. '2 + 2', 'sqrt(16)', 'pi * 5**2'",
                    }
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather conditions for a city",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "City name, e.g. 'New York', 'London', 'Tokyo'",
                    },
                    "unit": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                        "description": "Temperature unit",
                        "default": "celsius",
                    },
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "convert_units",
            "description": "Convert between units of measurement (distance, weight, temperature, volume)",
            "parameters": {
                "type": "object",
                "properties": {
                    "value": {"type": "number", "description": "Value to convert"},
                    "from_unit": {"type": "string", "description": "Source unit"},
                    "to_unit": {"type": "string", "description": "Target unit"},
                },
                "required": ["value", "from_unit", "to_unit"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Get the current date and time",
            "parameters": {
                "type": "object",
                "properties": {
                    "timezone": {"type": "string", "description": "Timezone name", "default": "UTC"},
                },
            },
        },
    },
]

TOOL_FUNCTIONS = {
    "calculator": calculator,
    "get_weather": get_weather,
    "convert_units": convert_units,
    "get_current_time": get_current_time,
}


if _OPENAI_AVAILABLE:
    class ToolUsingAgent:
        """
        Agent that uses multiple tools to answer user queries.
        Implements the OpenAI tool-calling loop.
        """

        def __init__(self, model: str = "gpt-4o") -> None:
            self._client = AsyncOpenAI()
            self._model = model
            self._system_prompt = (
                "You are a helpful assistant with access to several tools. "
                "Use them whenever they would help you give a more accurate or useful answer. "
                "When using the calculator, always show your work. "
                "Be concise and precise in your responses."
            )

        async def invoke(self, query: str) -> str:
            """Process a user query, invoking tools as needed."""
            messages = [
                {"role": "system", "content": self._system_prompt},
                {"role": "user", "content": query},
            ]

            for _ in range(10):  # max tool-calling iterations
                response = await self._client.chat.completions.create(
                    model=self._model,
                    messages=messages,
                    tools=TOOLS,
                    tool_choice="auto",
                )

                message = response.choices[0].message
                messages.append(message.model_dump(exclude_none=True))

                if not message.tool_calls:
                    return message.content or ""

                for tool_call in message.tool_calls:
                    fn_name = tool_call.function.name
                    fn_args = json.loads(tool_call.function.arguments)

                    logger.debug("Calling tool: %s(%s)", fn_name, fn_args)

                    if fn_name in TOOL_FUNCTIONS:
                        result = TOOL_FUNCTIONS[fn_name](**fn_args)
                    else:
                        result = {"error": f"Unknown tool: {fn_name}"}

                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": json.dumps(result),
                    })

            return "Max iterations reached"

    async def run_demo() -> None:
        """Demo the tool-using agent with various queries."""
        agent = ToolUsingAgent()

        queries = [
            "What is the square root of 144 plus the area of a circle with radius 7?",
            "What's the weather like in Tokyo right now?",
            "Convert 100 miles to kilometers and 72°F to Celsius",
            "What time is it?",
            "If I drive 250 km at an average speed of 80 km/h, how long will the trip take?",
        ]

        print("🔧 Tool-Using Agent Demo\n" + "=" * 60)
        for query in queries:
            print(f"\n❓ {query}")
            answer = await agent.invoke(query)
            print(f"💬 {answer}")

else:
    async def run_demo() -> None:
        print("ERROR: OpenAI not installed. Run: pip install openai")


if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        print("⚠️  OPENAI_API_KEY not set.")
        import sys
        sys.exit(1)
    asyncio.run(run_demo())
