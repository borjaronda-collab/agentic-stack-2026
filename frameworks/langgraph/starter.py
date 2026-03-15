"""
LangGraph Starter: Stateful Research Agent

A production-quality example demonstrating LangGraph's StateGraph API to build
a multi-node research agent with conditional routing, state persistence, and
structured outputs.
"""

from __future__ import annotations

import os
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# State definition
# ---------------------------------------------------------------------------

class ResearchState(TypedDict):
    """Shared state flowing through the research agent graph."""

    messages: Annotated[list[BaseMessage], add_messages]
    topic: str
    search_queries: list[str]
    search_results: list[dict[str, str]]
    analysis: str
    final_report: str
    iteration: int
    max_iterations: int
    status: Literal["researching", "analyzing", "writing", "done", "error"]


# ---------------------------------------------------------------------------
# Structured output schemas
# ---------------------------------------------------------------------------

class SearchPlan(BaseModel):
    """Plan containing search queries for researching a topic."""

    queries: list[str] = Field(
        description="List of search queries to gather information",
        min_length=1,
        max_length=5,
    )
    reasoning: str = Field(description="Why these queries will help research the topic")


class AnalysisResult(BaseModel):
    """Structured analysis of research findings."""

    key_findings: list[str] = Field(description="Main findings from the research")
    gaps: list[str] = Field(description="Information gaps requiring more research")
    needs_more_research: bool = Field(description="Whether more research iterations are needed")
    confidence: float = Field(description="Confidence score 0-1", ge=0.0, le=1.0)


# ---------------------------------------------------------------------------
# LLM setup
# ---------------------------------------------------------------------------

def get_llm(temperature: float = 0.0) -> ChatOpenAI:
    """Return a configured ChatOpenAI instance."""
    return ChatOpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        temperature=temperature,
        api_key=os.getenv("OPENAI_API_KEY"),
    )


# ---------------------------------------------------------------------------
# Node functions
# ---------------------------------------------------------------------------

def planner_node(state: ResearchState) -> dict[str, Any]:
    """Generate a search plan for the research topic."""
    llm = get_llm().with_structured_output(SearchPlan)

    system = SystemMessage(content=(
        "You are a research planner. Given a topic, generate targeted search queries "
        "to thoroughly research it. Be specific and diverse in your queries."
    ))
    human = HumanMessage(content=f"Create a research plan for: {state['topic']}")

    plan: SearchPlan = llm.invoke([system, human])  # type: ignore[assignment]

    return {
        "messages": [AIMessage(content=f"Research plan: {plan.reasoning}")],
        "search_queries": plan.queries,
        "status": "researching",
        "iteration": state.get("iteration", 0) + 1,
    }


def researcher_node(state: ResearchState) -> dict[str, Any]:
    """Simulate searching and gathering information (replace with real search API)."""
    results = []
    for query in state["search_queries"]:
        # In production: integrate Tavily, Serper, Bing, etc.
        results.append({
            "query": query,
            "source": f"https://example.com/search?q={query.replace(' ', '+')}",
            "content": (
                f"[Simulated result for '{query}'] "
                "Research indicates significant advances in this area. "
                "Key developments include improvements in efficiency, "
                "novel methodologies, and broader industry adoption. "
                "Multiple studies from leading institutions confirm these trends."
            ),
        })

    return {
        "messages": [AIMessage(content=f"Found {len(results)} research sources.")],
        "search_results": state.get("search_results", []) + results,
    }


def analyst_node(state: ResearchState) -> dict[str, Any]:
    """Analyze gathered research and determine if more data is needed."""
    llm = get_llm(temperature=0.1).with_structured_output(AnalysisResult)

    results_text = "\n\n".join(
        f"Query: {r['query']}\nSource: {r['source']}\nContent: {r['content']}"
        for r in state["search_results"]
    )

    system = SystemMessage(content=(
        "You are a research analyst. Analyze the provided research results "
        "and identify key findings, gaps, and whether more research is needed."
    ))
    human = HumanMessage(content=(
        f"Topic: {state['topic']}\n\nResearch Results:\n{results_text}\n\n"
        "Analyze these findings. Do we need more research?"
    ))

    analysis: AnalysisResult = llm.invoke([system, human])  # type: ignore[assignment]

    analysis_text = (
        f"Key Findings:\n"
        + "\n".join(f"• {f}" for f in analysis.key_findings)
        + f"\n\nConfidence: {analysis.confidence:.0%}"
    )

    return {
        "messages": [AIMessage(content=f"Analysis complete. Confidence: {analysis.confidence:.0%}")],
        "analysis": analysis_text,
        "status": "researching" if analysis.needs_more_research else "writing",
    }


def writer_node(state: ResearchState) -> dict[str, Any]:
    """Write a comprehensive final report from the research and analysis."""
    llm = get_llm(temperature=0.3)

    system = SystemMessage(content=(
        "You are a professional research writer. Write a clear, well-structured "
        "report based on the research findings. Use headers, bullet points, and "
        "a professional tone. Include an executive summary."
    ))
    human = HumanMessage(content=(
        f"Topic: {state['topic']}\n\n"
        f"Analysis:\n{state['analysis']}\n\n"
        "Write a comprehensive research report."
    ))

    response = llm.invoke([system, human])
    report = response.content if isinstance(response.content, str) else str(response.content)

    return {
        "messages": [AIMessage(content="Report written successfully.")],
        "final_report": report,
        "status": "done",
    }


def error_handler_node(state: ResearchState) -> dict[str, Any]:
    """Handle errors gracefully."""
    return {
        "messages": [AIMessage(content="An error occurred. Please try again.")],
        "status": "error",
        "final_report": "Error: Research could not be completed.",
    }


# ---------------------------------------------------------------------------
# Routing logic
# ---------------------------------------------------------------------------

def route_after_analysis(state: ResearchState) -> Literal["planner", "writer", "error_handler"]:
    """Determine next step after analysis."""
    if state["status"] == "error":
        return "error_handler"
    if state["status"] == "researching" and state.get("iteration", 0) < state.get("max_iterations", 3):
        return "planner"
    return "writer"


def route_after_writing(state: ResearchState) -> Literal["__end__", "error_handler"]:
    """End the workflow or handle write errors."""
    if state.get("status") == "error":
        return "error_handler"
    return "__end__"


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def build_research_graph() -> StateGraph:
    """Build and compile the research agent graph."""
    graph = StateGraph(ResearchState)

    # Add nodes
    graph.add_node("planner", planner_node)
    graph.add_node("researcher", researcher_node)
    graph.add_node("analyst", analyst_node)
    graph.add_node("writer", writer_node)
    graph.add_node("error_handler", error_handler_node)

    # Add edges
    graph.add_edge(START, "planner")
    graph.add_edge("planner", "researcher")
    graph.add_edge("researcher", "analyst")
    graph.add_conditional_edges(
        "analyst",
        route_after_analysis,
        {
            "planner": "planner",
            "writer": "writer",
            "error_handler": "error_handler",
        },
    )
    graph.add_conditional_edges(
        "writer",
        route_after_writing,
        {
            "__end__": END,
            "error_handler": "error_handler",
        },
    )
    graph.add_edge("error_handler", END)

    return graph


def compile_graph(use_checkpointer: bool = True) -> Any:
    """Compile the graph with optional memory checkpointing."""
    graph = build_research_graph()
    if use_checkpointer:
        memory = MemorySaver()
        return graph.compile(checkpointer=memory)
    return graph.compile()


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_research_agent(topic: str, thread_id: str = "research-001") -> str:
    """Run the research agent on a given topic and return the final report."""
    agent = compile_graph(use_checkpointer=True)

    initial_state: ResearchState = {
        "messages": [HumanMessage(content=f"Research: {topic}")],
        "topic": topic,
        "search_queries": [],
        "search_results": [],
        "analysis": "",
        "final_report": "",
        "iteration": 0,
        "max_iterations": 2,
        "status": "researching",
    }

    config = {"configurable": {"thread_id": thread_id}}

    print(f"\n🔍 Research Agent Starting...")
    print(f"   Topic: {topic}\n")

    final_state = None
    for step in agent.stream(initial_state, config=config):
        for node_name, node_output in step.items():
            status = node_output.get("status", "")
            msgs = node_output.get("messages", [])
            if msgs:
                last_msg = msgs[-1]
                content = last_msg.content if hasattr(last_msg, "content") else str(last_msg)
                print(f"[{node_name:12s}] {content[:100]}")
            final_state = node_output

    report = ""
    if final_state:
        report = final_state.get("final_report", "No report generated.")

    print("\n" + "═" * 60)
    print("📝 FINAL REPORT")
    print("═" * 60)
    print(report[:2000])
    return report


if __name__ == "__main__":
    run_research_agent(
        topic="The latest developments in agentic AI systems and multi-agent workflows in 2024-2025"
    )
