"""
PydanticAI Starter: Type-Safe Agent with Structured Outputs

Demonstrates PydanticAI's approach to type-safe AI agents with Pydantic
model outputs, dependency injection, tool use, and result validation.
"""

from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, field_validator
from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.models.openai import OpenAIModel


# ---------------------------------------------------------------------------
# Structured output models
# ---------------------------------------------------------------------------

class ResearchFindings(BaseModel):
    """Structured output for research results."""

    title: str = Field(description="Descriptive title for the research findings")
    summary: str = Field(description="Executive summary in 2-3 sentences")
    key_points: list[str] = Field(
        description="List of 3-7 key findings",
        min_length=2,
        max_length=10,
    )
    confidence_score: float = Field(
        description="Confidence in findings (0.0 to 1.0)",
        ge=0.0,
        le=1.0,
    )
    data_sources: list[str] = Field(
        description="List of data source descriptions used",
        min_length=1,
    )
    limitations: list[str] = Field(
        description="Known limitations or caveats",
        default_factory=list,
    )
    recommendations: list[str] = Field(
        description="Actionable recommendations based on findings",
        min_length=1,
        max_length=5,
    )

    @field_validator("confidence_score")
    @classmethod
    def round_confidence(cls, v: float) -> float:
        """Round confidence to 2 decimal places."""
        return round(v, 2)


class CodeAnalysis(BaseModel):
    """Structured output for code analysis."""

    language: str = Field(description="Programming language detected")
    quality_score: int = Field(description="Code quality score 1-10", ge=1, le=10)
    issues: list[dict[str, str]] = Field(
        description="List of issues with severity and description"
    )
    suggestions: list[str] = Field(description="Improvement suggestions")
    refactored_code: str | None = Field(
        description="Refactored version if improvements are significant",
        default=None,
    )
    is_production_ready: bool = Field(
        description="Whether the code is ready for production"
    )


class TravelPlan(BaseModel):
    """Structured travel planning output."""

    destination: str
    duration_days: int = Field(ge=1, le=365)
    estimated_budget_usd: float = Field(ge=0)
    itinerary: list[dict[str, Any]] = Field(description="Day-by-day itinerary")
    must_see: list[str] = Field(description="Top attractions to visit")
    tips: list[str] = Field(description="Local tips and advice")
    best_time_to_visit: str
    packing_list: list[str]


# ---------------------------------------------------------------------------
# Dependency injection
# ---------------------------------------------------------------------------

@dataclass
class ResearchDependencies:
    """Dependencies injected into research agent tools."""

    api_key: str
    max_results: int = 5
    include_citations: bool = True
    cache: dict[str, Any] | None = None


@dataclass
class CodeReviewDependencies:
    """Dependencies for code review agent."""

    language_preferences: list[str]
    style_guide: str = "PEP8"
    min_quality_score: int = 7


# ---------------------------------------------------------------------------
# Agent definitions
# ---------------------------------------------------------------------------

def get_model() -> OpenAIModel:
    """Create OpenAI model instance."""
    return OpenAIModel(
        os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        api_key=os.getenv("OPENAI_API_KEY"),
    )


# Research agent with typed output and dependency injection
research_agent: Agent[ResearchDependencies, ResearchFindings] = Agent(
    model=get_model(),
    result_type=ResearchFindings,
    system_prompt=(
        "You are a thorough research analyst. Gather information, analyze it critically, "
        "and return structured findings with confidence scores. Always be honest about "
        "limitations and base your confidence on evidence quality."
    ),
    deps_type=ResearchDependencies,
    retries=2,
)

# Code review agent
code_review_agent: Agent[CodeReviewDependencies, CodeAnalysis] = Agent(
    model=get_model(),
    result_type=CodeAnalysis,
    system_prompt=(
        "You are an expert code reviewer. Analyze code for quality, security, "
        "performance, and maintainability. Provide actionable feedback and "
        "concrete improvement suggestions."
    ),
    deps_type=CodeReviewDependencies,
    retries=1,
)

# Travel planning agent (no deps)
travel_agent: Agent[None, TravelPlan] = Agent(
    model=get_model(),
    result_type=TravelPlan,
    system_prompt=(
        "You are an expert travel planner with deep knowledge of destinations worldwide. "
        "Create detailed, practical travel plans tailored to the traveler's needs. "
        "Include realistic budget estimates and practical tips."
    ),
    retries=1,
)


# ---------------------------------------------------------------------------
# Tool definitions (with dependency injection)
# ---------------------------------------------------------------------------

@research_agent.tool
async def search_database(
    ctx: RunContext[ResearchDependencies],
    query: str,
    category: str = "general",
) -> list[dict[str, str]]:
    """Search the internal knowledge database."""
    # Access injected dependencies
    max_results = ctx.deps.max_results
    include_citations = ctx.deps.include_citations

    # Simulated results (replace with actual DB/search)
    results = [
        {
            "id": f"doc_{i}",
            "content": f"[Result {i}] Research on '{query}' in {category}: "
                       "Findings indicate consistent growth and adoption across industries.",
            "source": f"Research DB Entry #{i}" if include_citations else "Internal",
            "relevance": str(0.95 - i * 0.1),
        }
        for i in range(1, min(max_results, 4) + 1)
    ]
    return results


@research_agent.tool
async def get_statistics(
    ctx: RunContext[ResearchDependencies],
    topic: str,
    year: int = 2024,
) -> dict[str, Any]:
    """Retrieve statistical data for a topic."""
    _ = ctx  # deps available if needed
    return {
        "topic": topic,
        "year": year,
        "market_size_usd_billions": 150.5,
        "growth_rate_percent": 42.3,
        "adoption_rate_percent": 67.8,
        "key_players": ["Company A", "Company B", "Company C"],
        "data_source": "Simulated Statistics Database",
    }


@research_agent.result_validator
async def validate_research(
    ctx: RunContext[ResearchDependencies],
    result: ResearchFindings,
) -> ResearchFindings:
    """Validate research results meet quality bar."""
    if result.confidence_score < 0.3:
        raise ModelRetry(
            "Confidence score too low. Please conduct more thorough research "
            "and increase confidence or explain why confidence is limited."
        )
    if len(result.key_points) < 2:
        raise ModelRetry("Please provide at least 2 key points in your findings.")
    return result


@code_review_agent.tool
async def get_style_guide(
    ctx: RunContext[CodeReviewDependencies],
    language: str,
) -> dict[str, str]:
    """Get the style guide for a programming language."""
    style_guide = ctx.deps.style_guide
    guides = {
        "python": {
            "guide": style_guide,
            "rules": "Use 4-space indentation, max line length 100, type hints required",
            "tools": "ruff, mypy, black",
        },
        "javascript": {
            "guide": "Airbnb",
            "rules": "2-space indentation, semicolons optional, async/await preferred",
            "tools": "eslint, prettier",
        },
    }
    return guides.get(language.lower(), {"guide": "Standard", "rules": "Follow language conventions"})


# ---------------------------------------------------------------------------
# Demo runner
# ---------------------------------------------------------------------------

async def demo_research_agent() -> None:
    """Demonstrate the research agent with typed output."""
    print("\n" + "=" * 60)
    print("🔬 RESEARCH AGENT (Typed Output)")
    print("=" * 60)

    deps = ResearchDependencies(
        api_key=os.getenv("OPENAI_API_KEY", ""),
        max_results=3,
        include_citations=True,
    )

    result = await research_agent.run(
        "Research the current state and adoption of AI agent frameworks "
        "in enterprise software development.",
        deps=deps,
    )

    findings = result.data
    print(f"\n📑 Title: {findings.title}")
    print(f"📊 Confidence: {findings.confidence_score:.0%}")
    print(f"\n📝 Summary:\n{findings.summary}")
    print(f"\n🔑 Key Points ({len(findings.key_points)}):")
    for point in findings.key_points:
        print(f"   • {point}")
    print(f"\n✅ Recommendations:")
    for rec in findings.recommendations:
        print(f"   → {rec}")
    print(f"\n⚠️  Limitations:")
    for lim in findings.limitations:
        print(f"   ! {lim}")


async def demo_code_review_agent() -> None:
    """Demonstrate the code review agent."""
    print("\n" + "=" * 60)
    print("🔍 CODE REVIEW AGENT (Typed Output)")
    print("=" * 60)

    sample_code = '''
def process_user_data(data):
    result = []
    for item in data:
        try:
            result.append(item["name"] + " - " + str(item["age"]))
        except:
            pass
    return result
'''

    deps = CodeReviewDependencies(
        language_preferences=["python"],
        style_guide="PEP8",
        min_quality_score=7,
    )

    result = await code_review_agent.run(
        f"Review this Python code:\n```python{sample_code}```",
        deps=deps,
    )

    analysis = result.data
    print(f"\n🐍 Language: {analysis.language}")
    print(f"⭐ Quality Score: {analysis.quality_score}/10")
    print(f"🏭 Production Ready: {'✅' if analysis.is_production_ready else '❌'}")
    print(f"\n⚠️  Issues Found ({len(analysis.issues)}):")
    for issue in analysis.issues:
        print(f"   [{issue.get('severity', 'info').upper()}] {issue.get('description', '')}")
    print(f"\n💡 Suggestions:")
    for suggestion in analysis.suggestions:
        print(f"   • {suggestion}")


async def demo_travel_agent() -> None:
    """Demonstrate the travel planning agent."""
    print("\n" + "=" * 60)
    print("✈️  TRAVEL PLANNING AGENT (Typed Output)")
    print("=" * 60)

    result = await travel_agent.run(
        "Plan a 5-day trip to Kyoto, Japan for a solo traveler "
        "with a moderate budget of $1500 USD. I love temples, food, and photography."
    )

    plan = result.data
    print(f"\n🗺️  Destination: {plan.destination}")
    print(f"📅 Duration: {plan.duration_days} days")
    print(f"💰 Estimated Budget: ${plan.estimated_budget_usd:,.0f} USD")
    print(f"🌸 Best Time: {plan.best_time_to_visit}")
    print(f"\n⭐ Must See ({len(plan.must_see)}):")
    for attraction in plan.must_see[:3]:
        print(f"   • {attraction}")
    print(f"\n💡 Local Tips:")
    for tip in plan.tips[:3]:
        print(f"   → {tip}")


async def main() -> None:
    """Run all PydanticAI demos."""
    print("🦾 PydanticAI Type-Safe Agent Demo")
    print("=" * 60)
    print(f"Timestamp: {datetime.utcnow().isoformat()}Z\n")

    await demo_research_agent()
    await demo_code_review_agent()
    await demo_travel_agent()

    print("\n✅ All demos complete!")


if __name__ == "__main__":
    asyncio.run(main())
