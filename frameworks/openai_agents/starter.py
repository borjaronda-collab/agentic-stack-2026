"""
OpenAI Agents SDK Starter: Tool-Using Agent with Handoffs

Demonstrates the OpenAI Agents SDK with function tools, agent handoffs,
guardrails, and streaming responses. Features a triage agent that routes
to specialized research and coding agents.
"""

from __future__ import annotations

import asyncio
import json
import os
from datetime import datetime
from typing import Any

from agents import (
    Agent,
    GuardrailFunctionOutput,
    InputGuardrail,
    Runner,
    function_tool,
    handoff,
)
from pydantic import BaseModel


# ---------------------------------------------------------------------------
# Tool definitions
# ---------------------------------------------------------------------------

@function_tool
def web_search(query: str) -> str:
    """
    Search the web for information on a topic.

    Args:
        query: The search query string

    Returns:
        Search results as formatted text
    """
    # In production: integrate Tavily, Serper, or Bing
    return json.dumps({
        "query": query,
        "results": [
            {
                "title": f"Comprehensive guide to {query}",
                "url": "https://example.com/guide",
                "snippet": f"Latest research on {query} shows significant advances...",
            },
            {
                "title": f"{query} - Industry Report 2025",
                "url": "https://example.com/report",
                "snippet": "Market analysis indicates 200% growth in adoption...",
            },
            {
                "title": f"Getting started with {query}",
                "url": "https://example.com/tutorial",
                "snippet": "Step-by-step tutorial covering all the basics...",
            },
        ],
        "timestamp": datetime.utcnow().isoformat(),
    })


@function_tool
def get_documentation(technology: str, version: str = "latest") -> str:
    """
    Retrieve documentation for a technology or library.

    Args:
        technology: The technology name (e.g., 'langgraph', 'pydantic')
        version: The version to get docs for (default: 'latest')

    Returns:
        Documentation summary
    """
    docs_map = {
        "langgraph": "StateGraph-based framework for stateful multi-agent workflows.",
        "pydantic": "Data validation library using Python type annotations.",
        "fastapi": "Modern async web framework for building APIs with Python.",
        "openai": "Python client for OpenAI's API including GPT models.",
    }
    base_info = docs_map.get(technology.lower(), f"Documentation for {technology}")
    return f"{technology} ({version}): {base_info}\n\nAPI Reference: https://docs.example.com/{technology}"


@function_tool
def execute_code(code: str, language: str = "python") -> str:
    """
    Safely execute code in a sandboxed environment.

    Args:
        code: The code to execute
        language: Programming language (default: 'python')

    Returns:
        Execution output or error message
    """
    if language != "python":
        return f"Language {language} not supported in this sandbox."

    # Only allow safe operations for demo purposes
    forbidden = ["import os", "import sys", "exec(", "eval(", "__import__"]
    if any(f in code for f in forbidden):
        return "Error: Code contains restricted operations for security."

    try:
        # Limited execution context
        local_vars: dict[str, Any] = {}
        exec(code, {"__builtins__": {"print": print, "len": len, "range": range, "sum": sum}}, local_vars)  # noqa: S102
        return f"Code executed successfully.\nOutput: {local_vars}"
    except Exception as e:
        return f"Execution error: {type(e).__name__}: {e}"


@function_tool
def analyze_code(code: str) -> str:
    """
    Analyze code for quality, security issues, and improvements.

    Args:
        code: The source code to analyze

    Returns:
        Analysis report with issues and suggestions
    """
    issues = []
    suggestions = []

    if "print(" in code:
        suggestions.append("Consider using logging instead of print() in production")
    if "except:" in code or "except Exception:" in code:
        suggestions.append("Use specific exception types instead of broad except clauses")
    if len(code.split("\n")) > 50:
        suggestions.append("Consider breaking this into smaller functions")
    if "# " not in code:
        suggestions.append("Add inline comments to explain complex logic")

    return json.dumps({
        "issues": issues,
        "suggestions": suggestions,
        "complexity": "medium" if len(code) > 500 else "low",
        "lines": len(code.split("\n")),
    })


@function_tool
def get_current_time(timezone: str = "UTC") -> str:
    """
    Get the current date and time.

    Args:
        timezone: Timezone name (default: UTC)

    Returns:
        Current datetime string
    """
    return f"Current time ({timezone}): {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')} UTC"


# ---------------------------------------------------------------------------
# Guardrails
# ---------------------------------------------------------------------------

class SafetyCheck(BaseModel):
    is_safe: bool
    reasoning: str


async def safety_guardrail(ctx: Any, agent: Agent, input_data: str) -> GuardrailFunctionOutput:
    """Check input for harmful or inappropriate content."""
    harmful_keywords = ["hack", "exploit", "malware", "bypass security"]
    is_safe = not any(kw in input_data.lower() for kw in harmful_keywords)

    return GuardrailFunctionOutput(
        output_info=SafetyCheck(
            is_safe=is_safe,
            reasoning="Content check passed" if is_safe else "Potentially harmful content detected",
        ),
        tripwire_triggered=not is_safe,
    )


# ---------------------------------------------------------------------------
# Agent definitions
# ---------------------------------------------------------------------------

def create_research_agent() -> Agent:
    """Create a specialized research agent."""
    return Agent(
        name="ResearchAgent",
        instructions=(
            "You are a specialized research agent. Your job is to find accurate, "
            "up-to-date information on technical topics. Use the web_search and "
            "get_documentation tools to gather information. Always cite your sources "
            "and indicate when information might be outdated. Be thorough but concise."
        ),
        tools=[web_search, get_documentation, get_current_time],
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
    )


def create_coding_agent() -> Agent:
    """Create a specialized coding agent."""
    return Agent(
        name="CodingAgent",
        instructions=(
            "You are an expert software engineer. Help users with code reviews, "
            "debugging, implementation questions, and best practices. Use the "
            "analyze_code tool to review code quality and execute_code for simple "
            "demonstrations. Always provide clear explanations and production-ready code."
        ),
        tools=[analyze_code, execute_code, get_documentation],
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
    )


def create_triage_agent(
    research_agent: Agent,
    coding_agent: Agent,
) -> Agent:
    """Create a triage agent that routes requests to specialized agents."""
    return Agent(
        name="TriageAgent",
        instructions=(
            "You are a helpful AI assistant that routes user requests to the right "
            "specialist. For research questions, technical documentation, or current "
            "information queries, hand off to ResearchAgent. For code review, debugging, "
            "implementation help, or programming questions, hand off to CodingAgent. "
            "For simple questions you can answer directly, do so without handoff. "
            "Always be transparent about which agent you're routing to and why."
        ),
        handoffs=[
            handoff(research_agent, tool_name_override="research_specialist"),
            handoff(coding_agent, tool_name_override="coding_specialist"),
        ],
        tools=[get_current_time],
        input_guardrails=[InputGuardrail(guardrail_function=safety_guardrail)],
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
    )


# ---------------------------------------------------------------------------
# Demo runner
# ---------------------------------------------------------------------------

async def run_demo_queries() -> None:
    """Run demonstration queries through the agent system."""
    research_agent = create_research_agent()
    coding_agent = create_coding_agent()
    triage_agent = create_triage_agent(research_agent, coding_agent)

    queries = [
        "What time is it right now?",
        "Search for the latest developments in LangGraph and multi-agent systems.",
        "Review this Python code for issues:\n\ndef get_user(id):\n    try:\n        return db.query(id)\n    except:\n        print('error')\n        return None",
    ]

    for i, query in enumerate(queries, 1):
        print(f"\n{'=' * 60}")
        print(f"Query {i}: {query[:80]}...")
        print("=" * 60)

        try:
            result = await Runner.run(triage_agent, query)
            print(f"\n✅ Response:\n{result.final_output}")
        except Exception as e:
            print(f"❌ Error: {e}")


if __name__ == "__main__":
    print("🚀 OpenAI Agents SDK Demo")
    print("=" * 60)
    asyncio.run(run_demo_queries())
