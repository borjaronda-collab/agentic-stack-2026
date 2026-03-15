"""
Semantic Kernel Starter: Enterprise Agent with Plugins

Demonstrates Microsoft Semantic Kernel with a plugin-based enterprise agent
including native functions, semantic functions, kernel orchestration,
and memory integration.
"""

from __future__ import annotations

import asyncio
import os
from typing import Annotated

import semantic_kernel as sk
from semantic_kernel.connectors.ai.open_ai import (
    OpenAIChatCompletion,
    OpenAITextEmbedding,
)
from semantic_kernel.contents.chat_history import ChatHistory
from semantic_kernel.core_plugins import MathPlugin, TextPlugin, TimePlugin
from semantic_kernel.functions import kernel_function
from semantic_kernel.prompt_template import PromptTemplateConfig


# ---------------------------------------------------------------------------
# Custom plugins
# ---------------------------------------------------------------------------

class ResearchPlugin:
    """Plugin providing research capabilities."""

    @kernel_function(
        name="search_web",
        description="Search the web for information on a topic",
    )
    def search_web(
        self,
        query: Annotated[str, "The search query"],
    ) -> Annotated[str, "Search results"]:
        """Simulate web search (replace with real search API)."""
        return (
            f"Search results for '{query}':\n"
            "1. Recent developments show significant progress in this area.\n"
            "2. Industry adoption has grown 150% year-over-year.\n"
            "3. Leading companies are investing heavily in this technology.\n"
            "4. Open source alternatives are emerging rapidly.\n"
            "5. Expert consensus: this technology will be mainstream by 2026."
        )

    @kernel_function(
        name="summarize_text",
        description="Summarize a long piece of text into key points",
    )
    def summarize_text(
        self,
        text: Annotated[str, "The text to summarize"],
        max_points: Annotated[str, "Maximum number of points"] = "5",
    ) -> Annotated[str, "Summary"]:
        """Return a formatted summary prompt (SK will complete it)."""
        return f"Please summarize the following in {max_points} key points:\n\n{text}"


class DataPlugin:
    """Plugin for data processing operations."""

    @kernel_function(
        name="format_table",
        description="Format data as a markdown table",
    )
    def format_table(
        self,
        data: Annotated[str, "JSON-formatted data to display"],
        title: Annotated[str, "Table title"] = "Data",
    ) -> Annotated[str, "Markdown table"]:
        """Format simple key-value data as a markdown table."""
        import json
        try:
            parsed = json.loads(data)
            if isinstance(parsed, dict):
                rows = "\n".join(f"| {k} | {v} |" for k, v in parsed.items())
                return f"**{title}**\n\n| Key | Value |\n|-----|-------|\n{rows}"
        except (json.JSONDecodeError, TypeError):
            pass
        return f"**{title}**\n\n```\n{data}\n```"

    @kernel_function(
        name="calculate_metrics",
        description="Calculate basic statistics from a list of numbers",
    )
    def calculate_metrics(
        self,
        numbers: Annotated[str, "Comma-separated list of numbers"],
    ) -> Annotated[str, "Statistical summary"]:
        """Calculate mean, min, max of a number list."""
        try:
            nums = [float(n.strip()) for n in numbers.split(",")]
            return (
                f"Count: {len(nums)}, "
                f"Mean: {sum(nums)/len(nums):.2f}, "
                f"Min: {min(nums):.2f}, "
                f"Max: {max(nums):.2f}"
            )
        except (ValueError, ZeroDivisionError) as e:
            return f"Error calculating metrics: {e}"


class EmailPlugin:
    """Plugin for email-related operations."""

    @kernel_function(
        name="draft_email",
        description="Draft a professional email based on provided context",
    )
    def draft_email(
        self,
        recipient: Annotated[str, "Email recipient name"],
        subject: Annotated[str, "Email subject"],
        context: Annotated[str, "Context and key points for the email"],
        tone: Annotated[str, "Tone: formal/casual/technical"] = "formal",
    ) -> Annotated[str, "Drafted email"]:
        """Return a draft email (SK prompt will complete it)."""
        return (
            f"Draft a {tone} email to {recipient} with subject '{subject}'.\n"
            f"Key points to address:\n{context}\n\n"
            f"Format as a complete email with greeting and sign-off."
        )


# ---------------------------------------------------------------------------
# Kernel setup
# ---------------------------------------------------------------------------

def create_kernel() -> sk.Kernel:
    """Create and configure the Semantic Kernel."""
    kernel = sk.Kernel()

    # Add OpenAI chat service
    kernel.add_service(
        OpenAIChatCompletion(
            service_id="chat",
            ai_model_id=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            api_key=os.getenv("OPENAI_API_KEY"),
        )
    )

    # Register plugins
    kernel.add_plugin(ResearchPlugin(), plugin_name="Research")
    kernel.add_plugin(DataPlugin(), plugin_name="Data")
    kernel.add_plugin(EmailPlugin(), plugin_name="Email")
    kernel.add_plugin(MathPlugin(), plugin_name="Math")
    kernel.add_plugin(TimePlugin(), plugin_name="Time")
    kernel.add_plugin(TextPlugin(), plugin_name="Text")

    return kernel


# ---------------------------------------------------------------------------
# Semantic (prompt-based) functions
# ---------------------------------------------------------------------------

ANALYSIS_PROMPT = """
You are a senior business analyst. Analyze the following information and provide
a structured executive summary with actionable recommendations.

Context:
{{$input}}

Provide your analysis in this format:
## Executive Summary
[2-3 sentence overview]

## Key Findings
[3-5 bullet points]

## Risks
[2-3 bullet points]

## Recommendations
[3-5 actionable recommendations with priority levels]
"""

EXTRACTION_PROMPT = """
Extract the following information from the text below.
Return as a structured list.

Text: {{$input}}

Extract:
- Main topics covered
- Key entities (people, companies, technologies)
- Action items or next steps
- Important dates or deadlines
"""


def add_semantic_functions(kernel: sk.Kernel) -> None:
    """Add prompt-based semantic functions to the kernel."""
    kernel.add_function(
        plugin_name="Analysis",
        function_name="analyze",
        prompt=ANALYSIS_PROMPT,
        prompt_template_config=PromptTemplateConfig(
            template=ANALYSIS_PROMPT,
            description="Analyze text and produce executive summary",
        ),
    )

    kernel.add_function(
        plugin_name="Analysis",
        function_name="extract_info",
        prompt=EXTRACTION_PROMPT,
        prompt_template_config=PromptTemplateConfig(
            template=EXTRACTION_PROMPT,
            description="Extract structured information from text",
        ),
    )


# ---------------------------------------------------------------------------
# Agent with chat history
# ---------------------------------------------------------------------------

async def run_enterprise_agent(kernel: sk.Kernel) -> None:
    """Run an interactive enterprise agent using chat history."""
    print("\n" + "=" * 60)
    print("🏢 ENTERPRISE AGENT DEMO")
    print("=" * 60)

    chat_history = ChatHistory()
    chat_history.add_system_message(
        "You are an enterprise AI assistant with access to research, data analysis, "
        "email drafting, math, and time plugins. Help users with complex business tasks. "
        "Always use available plugins when relevant."
    )

    chat_service = kernel.get_service("chat")

    tasks = [
        "What's today's date and time?",
        "Calculate 15% of 2850 for me (that's a Q3 revenue figure).",
        "Search for recent developments in AI agent frameworks.",
    ]

    for task in tasks:
        print(f"\n👤 User: {task}")
        chat_history.add_user_message(task)

        result = await chat_service.get_chat_message_content(
            chat_history=chat_history,
            settings=kernel.get_prompt_execution_settings_from_service_id("chat"),
            kernel=kernel,
        )

        chat_history.add_assistant_message(str(result))
        print(f"🤖 Agent: {result}")


# ---------------------------------------------------------------------------
# Demo: Direct plugin invocation
# ---------------------------------------------------------------------------

async def run_plugin_demos(kernel: sk.Kernel) -> None:
    """Demonstrate direct plugin function invocation."""
    print("\n" + "=" * 60)
    print("🔌 PLUGIN DEMOS")
    print("=" * 60)

    # Math plugin
    result = await kernel.invoke(
        plugin_name="Math",
        function_name="add",
        number1=42,
        number2=58,
    )
    print(f"\n➕ Math.add(42, 58) = {result}")

    # Research plugin
    result = await kernel.invoke(
        plugin_name="Research",
        function_name="search_web",
        query="AI agent frameworks 2025",
    )
    print(f"\n🔍 Research.search_web:\n{result}")

    # Data plugin
    import json
    data = json.dumps({"Framework": "LangGraph", "Stars": "15k", "Language": "Python"})
    result = await kernel.invoke(
        plugin_name="Data",
        function_name="format_table",
        data=data,
        title="Framework Info",
    )
    print(f"\n📊 Data.format_table:\n{result}")

    # Analysis semantic function
    add_semantic_functions(kernel)
    result = await kernel.invoke(
        plugin_name="Analysis",
        function_name="extract_info",
        input=(
            "Q4 planning meeting: Team agreed to adopt LangGraph for the new agent "
            "project. Sarah will lead the implementation starting November 1st. "
            "Budget approved: $50k. Demo required by December 15th."
        ),
    )
    print(f"\n🔍 Analysis.extract_info:\n{result}")


async def main() -> None:
    """Main entry point."""
    print("🧠 Semantic Kernel Enterprise Agent")
    print("=" * 60)

    kernel = create_kernel()

    await run_plugin_demos(kernel)
    await run_enterprise_agent(kernel)


if __name__ == "__main__":
    asyncio.run(main())
