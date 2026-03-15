"""
Agno Starter: High-Performance Typed Agent

Demonstrates Agno's typed agent system with tool use, knowledge base,
memory, and multi-agent teams for a research and analysis workflow.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from textwrap import dedent
from typing import Any

from agno.agent import Agent
from agno.models.openai import OpenAIChat
from agno.team import Team
from agno.tools import tool


# ---------------------------------------------------------------------------
# Tool definitions (typed, with automatic schema generation)
# ---------------------------------------------------------------------------

@tool(description="Search the web for information on a topic")
def web_search(query: str, num_results: int = 3) -> list[dict[str, str]]:
    """
    Search the web for recent information.

    Args:
        query: The search query
        num_results: Number of results to return (1-10)

    Returns:
        List of search result dicts with title, url, snippet
    """
    # In production: use agno.tools.DuckDuckGoTools() or TavilyTools()
    return [
        {
            "title": f"Result {i}: {query} - Latest Analysis",
            "url": f"https://example.com/result-{i}",
            "snippet": (
                f"Research result {i} on '{query}': "
                "Analysis indicates significant developments in this area. "
                "Industry adoption is accelerating with major investments from "
                "leading technology companies. New methodologies are emerging."
            ),
        }
        for i in range(1, num_results + 1)
    ]


@tool(description="Get current date and time in ISO format")
def get_datetime(timezone: str = "UTC") -> str:
    """Get the current datetime."""
    return datetime.utcnow().isoformat() + "Z"


@tool(description="Calculate mathematical expressions")
def calculate(expression: str) -> dict[str, Any]:
    """
    Evaluate a mathematical expression safely.

    Args:
        expression: A Python arithmetic expression

    Returns:
        Result dict with expression and value
    """
    allowed = set("0123456789+-*/(). ")
    if not all(c in allowed for c in expression):
        return {"error": "Invalid characters", "expression": expression}
    try:
        value = eval(expression, {"__builtins__": {}})  # noqa: S307
        return {"expression": expression, "result": value}
    except Exception as e:
        return {"error": str(e), "expression": expression}


@tool(description="Analyze sentiment and key themes in text")
def analyze_text(text: str) -> dict[str, Any]:
    """
    Analyze text for sentiment and key themes.

    Args:
        text: The text to analyze

    Returns:
        Analysis result with sentiment, themes, and word count
    """
    words = text.lower().split()
    positive_words = {"good", "great", "excellent", "positive", "success", "growth", "advance"}
    negative_words = {"bad", "poor", "negative", "failure", "decline", "problem", "issue"}

    pos_count = sum(1 for w in words if w in positive_words)
    neg_count = sum(1 for w in words if w in negative_words)

    if pos_count > neg_count:
        sentiment = "positive"
    elif neg_count > pos_count:
        sentiment = "negative"
    else:
        sentiment = "neutral"

    return {
        "sentiment": sentiment,
        "confidence": 0.75,
        "word_count": len(words),
        "key_themes": ["technology", "development", "innovation"],
        "positive_indicators": pos_count,
        "negative_indicators": neg_count,
    }


@tool(description="Generate a structured report from data")
def generate_report(
    title: str,
    sections: list[str],
    data: dict[str, Any],
) -> str:
    """
    Generate a formatted markdown report.

    Args:
        title: Report title
        sections: List of section names
        data: Dictionary of data to include

    Returns:
        Formatted markdown report
    """
    report = [f"# {title}\n", f"*Generated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M')} UTC*\n"]

    for section in sections:
        report.append(f"\n## {section}\n")
        section_data = data.get(section.lower().replace(" ", "_"), {})
        if isinstance(section_data, dict):
            for key, value in section_data.items():
                report.append(f"- **{key}**: {value}")
        elif isinstance(section_data, list):
            for item in section_data:
                report.append(f"- {item}")
        else:
            report.append(str(section_data) if section_data else "[Content to be filled]")

    return "\n".join(report)


# ---------------------------------------------------------------------------
# Individual agents
# ---------------------------------------------------------------------------

def create_research_agent() -> Agent:
    """Create a specialized web research agent."""
    return Agent(
        name="ResearchAgent",
        role="Research Specialist",
        model=OpenAIChat(
            id=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            api_key=os.getenv("OPENAI_API_KEY"),
        ),
        tools=[web_search, get_datetime],
        instructions=dedent("""
            You are a thorough research specialist. When researching a topic:
            1. Use web_search with specific, targeted queries
            2. Search multiple angles (technical, business, current events)
            3. Synthesize findings into clear, organized summaries
            4. Always note the recency of information
            5. Provide source references
        """),
        show_tool_calls=True,
        markdown=True,
    )


def create_analyst_agent() -> Agent:
    """Create a specialized data analysis agent."""
    return Agent(
        name="AnalystAgent",
        role="Data Analyst",
        model=OpenAIChat(
            id=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            api_key=os.getenv("OPENAI_API_KEY"),
        ),
        tools=[analyze_text, calculate, generate_report],
        instructions=dedent("""
            You are a precise data analyst. Your responsibilities:
            1. Analyze provided data and research findings
            2. Identify patterns, trends, and key insights
            3. Calculate relevant metrics when needed
            4. Present findings clearly with supporting evidence
            5. Generate structured reports when requested
        """),
        show_tool_calls=True,
        markdown=True,
    )


def create_writer_agent() -> Agent:
    """Create a specialized content writing agent."""
    return Agent(
        name="WriterAgent",
        role="Content Writer",
        model=OpenAIChat(
            id=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            api_key=os.getenv("OPENAI_API_KEY"),
            temperature=0.7,
        ),
        tools=[generate_report],
        instructions=dedent("""
            You are a skilled technical writer. Your job is to:
            1. Transform research and analysis into compelling content
            2. Write clear, engaging prose for technical audiences
            3. Structure content logically with good flow
            4. Use concrete examples and analogies
            5. Ensure accuracy while maintaining readability
        """),
        show_tool_calls=False,
        markdown=True,
    )


# ---------------------------------------------------------------------------
# Multi-agent team
# ---------------------------------------------------------------------------

def create_research_team() -> Team:
    """Create a coordinated research and analysis team."""
    research_agent = create_research_agent()
    analyst_agent = create_analyst_agent()
    writer_agent = create_writer_agent()

    return Team(
        name="ResearchTeam",
        mode="coordinate",  # or "collaborate"
        model=OpenAIChat(
            id=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            api_key=os.getenv("OPENAI_API_KEY"),
        ),
        members=[research_agent, analyst_agent, writer_agent],
        instructions=dedent("""
            You coordinate a research team of specialists:
            - ResearchAgent: Gathers information from the web
            - AnalystAgent: Analyzes and synthesizes data
            - WriterAgent: Creates polished final content

            For each request:
            1. Have ResearchAgent gather relevant information
            2. Have AnalystAgent analyze and find insights
            3. Have WriterAgent produce the final deliverable
            4. Review and present the final result
        """),
        show_tool_calls=True,
        markdown=True,
    )


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

def run_single_agent_demo() -> None:
    """Demonstrate a single Agno agent."""
    print("\n" + "=" * 60)
    print("🤖 SINGLE AGENT DEMO")
    print("=" * 60)

    agent = create_research_agent()
    response = agent.run(
        "Search for the top 3 benefits of agentic AI systems and "
        "provide a brief analysis of each."
    )
    print(response.content if hasattr(response, "content") else str(response))


def run_team_demo() -> None:
    """Demonstrate multi-agent team coordination."""
    print("\n" + "=" * 60)
    print("👥 MULTI-AGENT TEAM DEMO")
    print("=" * 60)

    team = create_research_team()
    response = team.run(
        "Research and write a comprehensive 500-word overview of the "
        "state of AI agent frameworks in 2025. Include the top frameworks, "
        "their use cases, and adoption trends."
    )
    print(response.content if hasattr(response, "content") else str(response))


if __name__ == "__main__":
    print("⚡ Agno High-Performance Agent Framework Demo")
    print("=" * 60)
    run_single_agent_demo()
    run_team_demo()
