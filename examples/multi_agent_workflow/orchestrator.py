"""
Multi-Agent Workflow Orchestrator — CrewAI-based pipeline.

Demonstrates a 3-agent pipeline: Research → Analysis → Writing.
Each agent has a specific role, goal, and backstory.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass

logger = logging.getLogger(__name__)

try:
    from crewai import Agent, Crew, Process, Task
    from crewai.tools import BaseTool
    from langchain_openai import ChatOpenAI
    _CREWAI_AVAILABLE = True
except ImportError:
    _CREWAI_AVAILABLE = False
    logger.warning("CrewAI not installed. Run: pip install crewai langchain-openai")


@dataclass
class WorkflowConfig:
    """Configuration for the multi-agent workflow."""
    topic: str
    model: str = "gpt-4o"
    verbose: bool = True
    max_iter: int = 5


class WebSearchTool:
    """Simulated web search tool for CrewAI."""

    name: str = "web_search"
    description: str = "Search the web for current information about a topic"

    def _run(self, query: str) -> str:
        return f"""Web search results for '{query}':
        - Recent developments include advances in multi-agent systems
        - Key papers: AutoGen 2.0, LangGraph workflows, Agno framework
        - Industry trends: enterprise adoption, cost optimization, safety guardrails
        """


class DataAnalysisTool:
    """Data analysis and synthesis tool."""

    name: str = "analyze_data"
    description: str = "Analyze and synthesize information from multiple sources"

    def _run(self, data: str) -> str:
        return f"Analysis complete. Key themes identified: innovation, scalability, safety. Data: {data[:100]}..."


if _CREWAI_AVAILABLE:
    def create_crew(config: WorkflowConfig) -> Crew:
        """Create and return a configured research + content creation crew."""
        llm = ChatOpenAI(model=config.model, temperature=0.7)

        researcher = Agent(
            role="Senior Research Analyst",
            goal=f"Conduct thorough research on: {config.topic}",
            backstory=(
                "You are a meticulous research analyst with 15 years of experience "
                "in technology research. You excel at finding accurate information, "
                "identifying trends, and synthesizing complex topics into clear insights. "
                "You always verify information from multiple sources."
            ),
            verbose=config.verbose,
            allow_delegation=False,
            max_iter=config.max_iter,
            llm=llm,
        )

        analyst = Agent(
            role="Strategic Analyst",
            goal="Analyze research findings and identify key insights and implications",
            backstory=(
                "You are a strategic analyst who specializes in interpreting research data "
                "and identifying the broader implications for businesses and society. "
                "You excel at connecting dots between different pieces of information "
                "and providing actionable insights."
            ),
            verbose=config.verbose,
            allow_delegation=False,
            max_iter=config.max_iter,
            llm=llm,
        )

        writer = Agent(
            role="Content Director",
            goal="Transform research and analysis into compelling, publication-ready content",
            backstory=(
                "You are an award-winning content director with a background in both "
                "journalism and technology. You have a gift for making complex topics "
                "accessible without sacrificing accuracy. Your articles consistently "
                "achieve high engagement and are shared widely across the industry."
            ),
            verbose=config.verbose,
            allow_delegation=False,
            max_iter=config.max_iter,
            llm=llm,
        )

        research_task = Task(
            description=f"""
            Research the following topic thoroughly: {config.topic}

            Your research should cover:
            1. Current state of the technology/topic
            2. Key players, frameworks, or approaches
            3. Recent developments (last 6-12 months)
            4. Challenges and limitations
            5. Future outlook

            Provide at least 5 specific data points or facts.
            Format your output as a structured research brief.
            """,
            agent=researcher,
            expected_output="A comprehensive research brief with facts, statistics, and source attributions",
        )

        analysis_task = Task(
            description=f"""
            Using the research brief provided, conduct a deep analysis:

            1. Identify the 3 most significant trends or findings
            2. Assess the impact on businesses and practitioners
            3. Compare competing approaches or solutions
            4. Highlight risks and opportunities
            5. Provide a forward-looking perspective (6-12 months)

            Topic context: {config.topic}
            """,
            agent=analyst,
            expected_output="A strategic analysis document with trends, comparisons, and recommendations",
            context=[research_task],
        )

        writing_task = Task(
            description=f"""
            Write a comprehensive, publication-ready article based on the research and analysis.

            Requirements:
            - Title: Compelling and SEO-friendly
            - Length: 800-1200 words
            - Tone: Professional yet accessible
            - Structure: Introduction, 3-4 main sections, conclusion
            - Include: Specific examples, data points, and actionable takeaways
            - End with: A clear call to action or key recommendation

            Topic: {config.topic}
            """,
            agent=writer,
            expected_output="A complete, publication-ready article in Markdown format",
            context=[research_task, analysis_task],
        )

        crew = Crew(
            agents=[researcher, analyst, writer],
            tasks=[research_task, analysis_task, writing_task],
            process=Process.sequential,
            verbose=config.verbose,
        )

        return crew

    def run_workflow(topic: str, model: str = "gpt-4o") -> str:
        """Run the multi-agent content creation workflow."""
        config = WorkflowConfig(topic=topic, model=model)
        print(f"\n🚀 Starting Multi-Agent Workflow")
        print(f"📋 Topic: {topic}")
        print(f"🤖 Agents: Researcher → Analyst → Writer\n")
        print("=" * 60)

        crew = create_crew(config)
        result = crew.kickoff()

        print("\n" + "=" * 60)
        print("✅ Workflow complete!\n")
        return str(result)

else:
    def run_workflow(topic: str, model: str = "gpt-4o") -> str:
        print("ERROR: CrewAI not installed.")
        print("Install with: pip install crewai langchain-openai")
        return ""


if __name__ == "__main__":
    import sys

    topic = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "The impact of AI agents on software development in 2025"

    if not os.getenv("OPENAI_API_KEY"):
        print("⚠️  OPENAI_API_KEY not set.")
        sys.exit(1)

    result = run_workflow(topic)
    print(result)
