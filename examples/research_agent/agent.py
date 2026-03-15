"""
Research Agent — LangGraph-based autonomous research agent.

Searches the web, retrieves relevant documents, synthesizes information,
and produces a structured research report.
"""
from __future__ import annotations

import asyncio
import logging
import os
from typing import Any, TypedDict

logger = logging.getLogger(__name__)

try:
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
    from langchain_openai import ChatOpenAI
    from langgraph.graph import END, StateGraph
    from langgraph.prebuilt import ToolNode
    _LANGGRAPH_AVAILABLE = True
except ImportError:
    _LANGGRAPH_AVAILABLE = False
    logger.warning("LangGraph not installed. Run: pip install langgraph langchain-openai")


SYSTEM_PROMPT = """You are an expert research assistant. Your job is to:
1. Understand the user's research question
2. Search for relevant, authoritative information
3. Synthesize findings into a clear, structured report
4. Cite sources and note uncertainties

Always be factual, cite your sources, and structure your output clearly.
"""


class ResearchState(TypedDict):
    """State schema for the research agent graph."""
    messages: list
    query: str
    research_complete: bool
    sources: list[str]
    report: str | None


def web_search(query: str) -> str:
    """
    Simulated web search tool.
    In production, replace with Tavily, Serper, or Bing Search API.
    """
    # Simulate search results
    return f"""Search results for: "{query}"

1. **AI Agents in 2025: A Comprehensive Overview** (techreview.com)
   Modern AI agents combine LLMs with tool use, memory systems, and multi-agent
   coordination. Key frameworks include LangGraph, CrewAI, and AutoGen.

2. **The Rise of Agentic AI** (nature.com)
   Agentic AI systems exhibit goal-directed behavior, planning capabilities,
   and the ability to take autonomous actions in complex environments.

3. **Production AI Agent Architecture** (arxiv.org)
   Best practices for deploying AI agents at scale: observability, reliability,
   and safety guardrails are critical for production systems.
"""


def fetch_webpage(url: str) -> str:
    """
    Fetch and extract text from a webpage.
    In production, use requests + BeautifulSoup or a dedicated scraper.
    """
    return f"[Content from {url}]\nThis page discusses AI agent architectures..."


def summarize_sources(sources: list[str]) -> str:
    """Summarize a list of source snippets into a cohesive paragraph."""
    return f"Summary of {len(sources)} sources: Key findings include advances in multi-agent coordination, RAG-augmented reasoning, and production deployment patterns."


if _LANGGRAPH_AVAILABLE:
    from langchain_core.tools import tool

    @tool
    def search_web(query: str) -> str:
        """Search the web for information about a topic."""
        return web_search(query)

    @tool
    def get_webpage(url: str) -> str:
        """Fetch and read the contents of a webpage."""
        return fetch_webpage(url)

    TOOLS = [search_web, get_webpage]

    def create_research_agent(model: str = "gpt-4o") -> Any:
        """Create and compile the research agent graph."""
        llm = ChatOpenAI(model=model, temperature=0, streaming=True)
        llm_with_tools = llm.bind_tools(TOOLS)

        def call_model(state: ResearchState) -> dict:
            messages = state["messages"]
            response = llm_with_tools.invoke(messages)
            return {"messages": messages + [response]}

        def should_continue(state: ResearchState) -> str:
            last_message = state["messages"][-1]
            if hasattr(last_message, "tool_calls") and last_message.tool_calls:
                return "tools"
            return "finalize"

        def finalize_report(state: ResearchState) -> dict:
            """Generate the final structured research report."""
            messages = state["messages"]
            finalize_prompt = (
                "Based on your research, write a comprehensive report with:\n"
                "1. Executive Summary\n"
                "2. Key Findings\n"
                "3. Supporting Evidence\n"
                "4. Conclusions\n"
                "5. Sources\n\n"
                "Format in Markdown."
            )
            messages_with_prompt = messages + [HumanMessage(content=finalize_prompt)]
            response = llm.invoke(messages_with_prompt)
            return {
                "messages": messages + [response],
                "report": response.content,
                "research_complete": True,
            }

        tool_node = ToolNode(TOOLS)

        graph = StateGraph(ResearchState)
        graph.add_node("agent", call_model)
        graph.add_node("tools", tool_node)
        graph.add_node("finalize", finalize_report)

        graph.set_entry_point("agent")
        graph.add_conditional_edges("agent", should_continue, {
            "tools": "tools",
            "finalize": "finalize",
        })
        graph.add_edge("tools", "agent")
        graph.add_edge("finalize", END)

        return graph.compile()

    async def run_research_agent(query: str, model: str = "gpt-4o") -> str:
        """Run the research agent and return the final report."""
        agent = create_research_agent(model)

        initial_state: ResearchState = {
            "messages": [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=f"Please research the following topic: {query}"),
            ],
            "query": query,
            "research_complete": False,
            "sources": [],
            "report": None,
        }

        print(f"\n🔍 Researching: {query}\n")

        final_state = None
        async for chunk in agent.astream(initial_state, stream_mode="values"):
            final_state = chunk
            last_msg = chunk["messages"][-1]
            if hasattr(last_msg, "content") and last_msg.content:
                if isinstance(last_msg, AIMessage):
                    print(f"  Agent: {last_msg.content[:100]}...")

        if final_state and final_state.get("report"):
            print("\n✅ Research complete!\n")
            print("=" * 60)
            print(final_state["report"])
            return final_state["report"]
        return "Research incomplete"


else:
    async def run_research_agent(query: str, model: str = "gpt-4o") -> str:
        print("ERROR: LangGraph not installed.")
        print("Install with: pip install langgraph langchain-openai")
        return ""


if __name__ == "__main__":
    import sys

    query = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "Latest advances in AI agents 2025"

    if not os.getenv("OPENAI_API_KEY"):
        print("⚠️  OPENAI_API_KEY not set. Set it before running:")
        print("   export OPENAI_API_KEY=sk-...")
        sys.exit(1)

    asyncio.run(run_research_agent(query))
