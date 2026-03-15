"""
CrewAI Starter: Content Creation Workflow

A production-quality CrewAI example demonstrating a multi-agent content
creation pipeline with a Strategist, Researcher, Writer, and Editor working
together to produce high-quality blog content.
"""

from __future__ import annotations

import os
from textwrap import dedent

from crewai import Agent, Crew, Process, Task
from crewai.tools import BaseTool
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Custom tools
# ---------------------------------------------------------------------------

class WebSearchInput(BaseModel):
    query: str = Field(description="The search query to execute")


class WebSearchTool(BaseTool):
    """Simulated web search tool (replace with Serper/Tavily in production)."""

    name: str = "web_search"
    description: str = "Search the web for information on a given topic"
    args_schema: type[BaseModel] = WebSearchInput

    def _run(self, query: str) -> str:
        # In production: use SerperDevTool or TavilySearchResults
        return dedent(f"""
            Search results for: "{query}"

            1. Recent studies show significant growth in {query.split()[0]} adoption
               - 73% increase in enterprise usage year-over-year
               - Major companies deploying at scale: Google, Microsoft, Meta

            2. Key technical developments in the field:
               - Improved efficiency through novel architectures
               - Better alignment techniques reducing hallucinations
               - Multimodal capabilities becoming standard

            3. Industry expert perspectives:
               - "This represents a fundamental shift in how we build software"
               - Projected market size: $500B by 2026
               - Skills gap: 2M unfilled positions globally
        """).strip()


class KeywordResearchInput(BaseModel):
    topic: str = Field(description="The topic to research keywords for")


class KeywordResearchTool(BaseTool):
    """SEO keyword research tool."""

    name: str = "keyword_research"
    description: str = "Research SEO keywords and search volume for a topic"
    args_schema: type[BaseModel] = KeywordResearchInput

    def _run(self, topic: str) -> str:
        return dedent(f"""
            Keyword Research for: "{topic}"

            Primary Keywords (high volume, moderate competition):
            - "{topic}" - 45,000 searches/mo, CPC: $4.20
            - "{topic} tutorial" - 22,000 searches/mo, CPC: $2.10
            - "how to use {topic}" - 18,000 searches/mo, CPC: $1.80

            Long-tail Keywords (lower volume, high intent):
            - "best {topic} for beginners 2025" - 3,200 searches/mo
            - "{topic} vs alternatives comparison" - 2,800 searches/mo
            - "{topic} production examples" - 1,900 searches/mo

            Recommended focus: Primary + 2-3 long-tail keywords
            Target word count: 2,000-2,500 words for ranking
        """).strip()


# ---------------------------------------------------------------------------
# Agent definitions
# ---------------------------------------------------------------------------

def create_agents(topic: str) -> dict[str, Agent]:
    """Create the content creation crew agents."""
    llm_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    strategist = Agent(
        role="Content Strategist",
        goal=dedent(f"""
            Develop a compelling content strategy for articles about {topic}.
            Identify the target audience, key angles, and unique value propositions
            that will make the content stand out.
        """),
        backstory=dedent("""
            You are a seasoned content strategist with 10+ years of experience
            in tech content marketing. You have a deep understanding of audience
            psychology and know what makes technical content go viral. You've
            worked with leading tech companies to build their thought leadership.
        """),
        verbose=True,
        allow_delegation=False,
        llm=llm_model,
    )

    researcher = Agent(
        role="Research Specialist",
        goal=dedent(f"""
            Gather comprehensive, accurate, and up-to-date information about {topic}.
            Find statistics, expert opinions, real-world examples, and emerging trends.
        """),
        backstory=dedent("""
            You are a meticulous research specialist with expertise in technology
            and AI. You have a talent for finding credible sources, identifying
            emerging trends, and synthesizing complex information into clear insights.
            You always cite sources and verify claims.
        """),
        verbose=True,
        allow_delegation=False,
        tools=[WebSearchTool(), KeywordResearchTool()],
        llm=llm_model,
    )

    writer = Agent(
        role="Senior Content Writer",
        goal=dedent("""
            Write engaging, informative, and SEO-optimized content that educates
            the target audience. Create content that is both technically accurate
            and accessible to developers at various skill levels.
        """),
        backstory=dedent("""
            You are an award-winning technical writer who has authored dozens of
            popular articles on AI and software development. Your writing style
            combines technical depth with readability, making complex topics
            accessible without sacrificing accuracy.
        """),
        verbose=True,
        allow_delegation=False,
        llm=llm_model,
    )

    editor = Agent(
        role="Senior Editor",
        goal=dedent("""
            Review and polish content to ensure it meets the highest quality
            standards. Improve clarity, fix errors, enhance structure, and ensure
            the content fully achieves its strategic goals.
        """),
        backstory=dedent("""
            You are a senior editor with a background in technical publishing.
            You have an eagle eye for errors, a talent for improving prose,
            and deep expertise in content structure and readability. You ensure
            every piece meets publication standards.
        """),
        verbose=True,
        allow_delegation=False,
        llm=llm_model,
    )

    return {
        "strategist": strategist,
        "researcher": researcher,
        "writer": writer,
        "editor": editor,
    }


# ---------------------------------------------------------------------------
# Task definitions
# ---------------------------------------------------------------------------

def create_tasks(topic: str, agents: dict[str, Agent]) -> list[Task]:
    """Create the content creation pipeline tasks."""

    strategy_task = Task(
        description=dedent(f"""
            Develop a content strategy for an article about: {topic}

            Deliverables:
            1. Target audience profile (who are they, what do they know)
            2. Three potential article angles with titles
            3. Key messages to communicate
            4. Recommended structure/format
            5. Calls-to-action

            Choose the most compelling angle and explain your rationale.
        """),
        expected_output=dedent("""
            A structured content strategy document with:
            - Audience profile
            - Chosen article angle and title
            - 5-7 key messages
            - Recommended article structure
            - Target word count and format
        """),
        agent=agents["strategist"],
    )

    research_task = Task(
        description=dedent(f"""
            Research the topic: {topic}

            Using the strategy provided, gather:
            1. Current statistics and data points (with sources)
            2. Expert opinions and quotes
            3. Real-world use cases and examples
            4. Common misconceptions to address
            5. SEO keywords to target
            6. Related topics and subtopics

            Use the web_search and keyword_research tools.
        """),
        expected_output=dedent("""
            A comprehensive research brief containing:
            - 5+ statistics with sources
            - 3+ expert perspectives
            - 3+ real-world examples
            - Top 5 SEO keywords
            - Key points to address
        """),
        agent=agents["researcher"],
        context=[strategy_task],
    )

    writing_task = Task(
        description=dedent(f"""
            Write a comprehensive blog article about: {topic}

            Requirements:
            - Use the strategy and research provided
            - 800-1200 words (for this demo)
            - Include: introduction, 3-4 main sections, conclusion
            - Incorporate SEO keywords naturally
            - Add code examples where relevant
            - Use headers, bullet points for readability
            - Include a compelling call-to-action
        """),
        expected_output=dedent("""
            A complete, publication-ready blog article with:
            - Engaging title and introduction
            - Well-structured body with headers
            - Code examples (if applicable)
            - Clear conclusion with CTA
            - SEO-friendly throughout
        """),
        agent=agents["writer"],
        context=[strategy_task, research_task],
    )

    editing_task = Task(
        description=dedent("""
            Review and polish the drafted article.

            Editing checklist:
            1. Fix any grammatical or spelling errors
            2. Improve sentence flow and readability
            3. Verify technical accuracy
            4. Strengthen the introduction and conclusion
            5. Ensure headers are compelling
            6. Check SEO keyword placement is natural
            7. Verify the CTA is clear and actionable
            8. Add meta description (150-160 chars)

            Return the final polished version with a brief editor's note
            explaining key improvements made.
        """),
        expected_output=dedent("""
            The final polished article plus:
            - Meta description (150-160 chars)
            - Editor's note with key improvements
            - Readability score assessment
        """),
        agent=agents["editor"],
        context=[writing_task],
    )

    return [strategy_task, research_task, writing_task, editing_task]


# ---------------------------------------------------------------------------
# Crew assembly and execution
# ---------------------------------------------------------------------------

def run_content_crew(topic: str) -> str:
    """Assemble and run the content creation crew."""
    print(f"\n🚀 Content Creation Crew Starting...")
    print(f"   Topic: {topic}\n")
    print("=" * 60)

    agents = create_agents(topic)
    tasks = create_tasks(topic, agents)

    crew = Crew(
        agents=list(agents.values()),
        tasks=tasks,
        process=Process.sequential,
        verbose=True,
        memory=False,  # Set True to enable cross-task memory
        max_rpm=10,    # Rate limit API calls
    )

    result = crew.kickoff()

    print("\n" + "=" * 60)
    print("✅ CONTENT CREATION COMPLETE")
    print("=" * 60)

    output = result.raw if hasattr(result, "raw") else str(result)
    print(output[:3000])
    return output


if __name__ == "__main__":
    run_content_crew(
        topic="Agentic AI: Building Production Multi-Agent Systems in 2025"
    )
