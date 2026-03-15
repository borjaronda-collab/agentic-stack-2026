"""
AutoGen Starter: Conversational Multi-Agent System with Memory

Demonstrates AutoGen's multi-agent conversation capabilities including
AssistantAgent, a UserProxyAgent, group chats, and memory patterns.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Any

import autogen
from autogen import AssistantAgent, GroupChat, GroupChatManager, UserProxyAgent


# ---------------------------------------------------------------------------
# LLM configuration
# ---------------------------------------------------------------------------

def get_llm_config() -> dict[str, Any]:
    """Build the LLM configuration for AutoGen agents."""
    return {
        "config_list": [
            {
                "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                "api_key": os.getenv("OPENAI_API_KEY"),
            }
        ],
        "temperature": 0.1,
        "timeout": 120,
        "cache_seed": 42,  # Set to None to disable caching
    }


# ---------------------------------------------------------------------------
# Simple memory store
# ---------------------------------------------------------------------------

class SimpleMemory:
    """In-memory store for agent conversation context."""

    def __init__(self) -> None:
        self._store: list[dict[str, Any]] = []

    def add(self, role: str, content: str) -> None:
        self._store.append({
            "role": role,
            "content": content,
            "timestamp": datetime.utcnow().isoformat(),
        })

    def get_context(self, max_items: int = 10) -> str:
        recent = self._store[-max_items:]
        if not recent:
            return "No previous context."
        lines = [f"[{m['role']}]: {m['content'][:200]}" for m in recent]
        return "\n".join(lines)

    def clear(self) -> None:
        self._store.clear()


# ---------------------------------------------------------------------------
# Demo 1: Two-agent conversation
# ---------------------------------------------------------------------------

def run_two_agent_demo(task: str) -> None:
    """Demonstrate a two-agent conversation between assistant and user proxy."""
    print("\n" + "=" * 60)
    print("🤖 DEMO 1: Two-Agent Conversation")
    print("=" * 60)
    print(f"Task: {task}\n")

    llm_config = get_llm_config()

    assistant = AssistantAgent(
        name="PythonExpert",
        system_message=(
            "You are an expert Python developer. When asked to write code, "
            "provide clean, well-commented, production-ready Python code. "
            "Always explain your implementation choices. Reply TERMINATE when done."
        ),
        llm_config=llm_config,
    )

    user_proxy = UserProxyAgent(
        name="Developer",
        human_input_mode="NEVER",  # Set to "ALWAYS" for interactive mode
        max_consecutive_auto_reply=3,
        is_termination_msg=lambda x: "TERMINATE" in x.get("content", ""),
        code_execution_config=False,  # Set to {"work_dir": "coding"} to enable
        system_message="You are a developer requesting code assistance.",
    )

    user_proxy.initiate_chat(
        assistant,
        message=task,
        max_turns=4,
    )


# ---------------------------------------------------------------------------
# Demo 2: Group chat with multiple specialized agents
# ---------------------------------------------------------------------------

def run_group_chat_demo(problem: str) -> None:
    """Demonstrate a group chat with specialized agents collaborating."""
    print("\n" + "=" * 60)
    print("👥 DEMO 2: Group Chat - Technical Review Board")
    print("=" * 60)
    print(f"Problem: {problem}\n")

    llm_config = get_llm_config()

    # Specialized agents
    architect = AssistantAgent(
        name="SolutionArchitect",
        system_message=(
            "You are a senior solution architect. You design high-level system "
            "architectures, identify key components, and evaluate technical tradeoffs. "
            "Be concise and focus on the big picture."
        ),
        llm_config=llm_config,
    )

    engineer = AssistantAgent(
        name="SeniorEngineer",
        system_message=(
            "You are a senior software engineer. You focus on implementation details, "
            "performance considerations, and practical code patterns. Provide specific, "
            "actionable technical recommendations."
        ),
        llm_config=llm_config,
    )

    security_expert = AssistantAgent(
        name="SecurityExpert",
        system_message=(
            "You are a security expert. You identify security risks, suggest mitigations, "
            "and ensure solutions follow security best practices. Always consider "
            "authentication, authorization, and data protection."
        ),
        llm_config=llm_config,
    )

    critic = AssistantAgent(
        name="Critic",
        system_message=(
            "You are a technical critic. Your job is to identify weaknesses, edge cases, "
            "and potential failure modes in proposed solutions. Be constructive but thorough. "
            "End your final message with TERMINATE when the discussion is complete."
        ),
        llm_config=llm_config,
    )

    user_proxy = UserProxyAgent(
        name="ProductManager",
        human_input_mode="NEVER",
        max_consecutive_auto_reply=0,
        is_termination_msg=lambda x: "TERMINATE" in x.get("content", ""),
        code_execution_config=False,
        system_message="You are a product manager who poses technical challenges.",
    )

    group_chat = GroupChat(
        agents=[user_proxy, architect, engineer, security_expert, critic],
        messages=[],
        max_round=8,
        speaker_selection_method="auto",
        allow_repeat_speaker=False,
    )

    manager = GroupChatManager(
        groupchat=group_chat,
        llm_config=llm_config,
        system_message=(
            "You manage a technical review board. Guide the discussion to be "
            "productive and ensure all experts contribute their perspective."
        ),
    )

    user_proxy.initiate_chat(
        manager,
        message=problem,
        max_turns=8,
    )


# ---------------------------------------------------------------------------
# Demo 3: Agent with tool use
# ---------------------------------------------------------------------------

def calculator_tool(expression: str) -> str:
    """Safe arithmetic calculator tool."""
    # Only allow basic arithmetic
    allowed_chars = set("0123456789+-*/(). ")
    if not all(c in allowed_chars for c in expression):
        return "Error: Invalid characters in expression"
    try:
        result = eval(expression, {"__builtins__": {}})  # noqa: S307
        return f"Result: {result}"
    except Exception as e:
        return f"Error: {e}"


def weather_tool(city: str) -> str:
    """Simulated weather tool."""
    # In production: call a real weather API
    return json.dumps({
        "city": city,
        "temperature": "22°C",
        "condition": "Partly cloudy",
        "humidity": "65%",
        "wind": "15 km/h NW",
    })


def run_tool_use_demo() -> None:
    """Demonstrate agents with custom tool use."""
    print("\n" + "=" * 60)
    print("🔧 DEMO 3: Agent with Tools")
    print("=" * 60)

    llm_config = get_llm_config()

    # Register tools with function definitions
    tools = [
        {
            "type": "function",
            "function": {
                "name": "calculator",
                "description": "Perform arithmetic calculations",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "expression": {
                            "type": "string",
                            "description": "The arithmetic expression to evaluate",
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
                "description": "Get current weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {
                            "type": "string",
                            "description": "The city name",
                        }
                    },
                    "required": ["city"],
                },
            },
        },
    ]

    tool_llm_config = {**get_llm_config(), "tools": tools}

    assistant = AssistantAgent(
        name="ToolAssistant",
        system_message=(
            "You are a helpful assistant with access to a calculator and weather tool. "
            "Use tools when needed to provide accurate answers. Reply TERMINATE when done."
        ),
        llm_config=tool_llm_config,
    )

    user_proxy = UserProxyAgent(
        name="User",
        human_input_mode="NEVER",
        max_consecutive_auto_reply=3,
        is_termination_msg=lambda x: "TERMINATE" in x.get("content", ""),
        code_execution_config=False,
        function_map={
            "calculator": lambda expression: calculator_tool(expression),
            "get_weather": lambda city: weather_tool(city),
        },
    )

    user_proxy.initiate_chat(
        assistant,
        message=(
            "I need two things: (1) What is 15% tip on a $87.50 restaurant bill? "
            "(2) What's the weather like in Tokyo right now?"
        ),
        max_turns=4,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run_two_agent_demo(
        "Write a Python function that implements a retry decorator with "
        "exponential backoff and jitter. Include type hints and docstrings."
    )

    run_group_chat_demo(
        "We're building a real-time chat application that needs to scale to "
        "1 million concurrent users. What architecture should we use and what "
        "are the key technical challenges?"
    )

    run_tool_use_demo()
