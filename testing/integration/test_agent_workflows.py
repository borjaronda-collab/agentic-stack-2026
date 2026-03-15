"""
Integration Tests for Agent Workflows

Tests for end-to-end agent workflow patterns including multi-step
conversations, tool chains, memory persistence, and error recovery.
These tests use test doubles to avoid real API calls.
"""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# Test agent workflow simulation
# ---------------------------------------------------------------------------

class AgentWorkflowSimulator:
    """
    Simulates a complete agent workflow for integration testing.
    Includes: planning → tool execution → synthesis → response.
    """

    def __init__(self, llm_fn: Any, tools: dict[str, Any]) -> None:
        self._llm = llm_fn
        self._tools = tools
        self._execution_log: list[dict[str, Any]] = []

    async def run(self, task: str, max_steps: int = 5) -> dict[str, Any]:
        """Execute a multi-step agent workflow."""
        result = {
            "task": task,
            "steps": [],
            "final_answer": "",
            "success": False,
            "error": None,
        }

        try:
            # Step 1: Plan
            plan = await self._plan(task)
            result["steps"].append({"type": "plan", "output": plan})

            # Step 2: Execute tools
            tool_results = []
            for step in plan.get("tool_calls", []):
                tool_name = step.get("tool")
                tool_args = step.get("args", {})
                if tool_name in self._tools:
                    output = await self._call_tool(tool_name, tool_args)
                    tool_results.append({"tool": tool_name, "output": output})
                    result["steps"].append({"type": "tool_call", "tool": tool_name, "output": output})

            # Step 3: Synthesize
            answer = await self._synthesize(task, tool_results)
            result["final_answer"] = answer
            result["success"] = True

        except Exception as e:
            result["error"] = str(e)
            result["success"] = False

        return result

    async def _plan(self, task: str) -> dict[str, Any]:
        """Ask LLM to plan tool calls for the task."""
        response = await self._llm(f"Plan tool calls for: {task}")
        return {"tool_calls": [{"tool": "search", "args": {"query": task}}], "plan": response}

    async def _call_tool(self, tool_name: str, args: dict[str, Any]) -> Any:
        """Execute a tool and log the call."""
        self._execution_log.append({"tool": tool_name, "args": args})
        tool_fn = self._tools[tool_name]
        if asyncio.iscoroutinefunction(tool_fn):
            return await tool_fn(**args)
        return tool_fn(**args)

    async def _synthesize(self, task: str, tool_results: list[dict[str, Any]]) -> str:
        """Synthesize tool results into a final answer."""
        results_str = "\n".join(f"- {r['tool']}: {r['output']}" for r in tool_results)
        return await self._llm(f"Synthesize for '{task}':\n{results_str}")

    @property
    def execution_log(self) -> list[dict[str, Any]]:
        return list(self._execution_log)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_search_tool() -> AsyncMock:
    """Mock search tool that returns predictable results."""
    tool = AsyncMock()
    tool.return_value = "Search results: AI agents are becoming increasingly capable."
    return tool


@pytest.fixture
def mock_summarize_tool() -> AsyncMock:
    """Mock summarize tool."""
    tool = AsyncMock()
    tool.return_value = "Summary: AI agents use LLMs for task automation."
    return tool


@pytest.fixture
def mock_llm() -> AsyncMock:
    """Mock LLM callable."""
    llm = AsyncMock()
    llm.return_value = "Based on the research, AI agents are transforming software development."
    return llm


@pytest.fixture
def workflow_simulator(
    mock_llm: AsyncMock,
    mock_search_tool: AsyncMock,
    mock_summarize_tool: AsyncMock,
) -> AgentWorkflowSimulator:
    """Create a workflow simulator with mock dependencies."""
    return AgentWorkflowSimulator(
        llm_fn=mock_llm,
        tools={
            "search": mock_search_tool,
            "summarize": mock_summarize_tool,
        },
    )


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------

class TestAgentWorkflowIntegration:
    """Integration tests for the complete agent workflow."""

    @pytest.mark.asyncio
    async def test_successful_workflow_execution(
        self, workflow_simulator: AgentWorkflowSimulator
    ) -> None:
        """Complete workflow should succeed and return an answer."""
        result = await workflow_simulator.run("Research AI agent frameworks")
        assert result["success"] is True
        assert isinstance(result["final_answer"], str)
        assert len(result["final_answer"]) > 0

    @pytest.mark.asyncio
    async def test_workflow_executes_tool_calls(
        self, workflow_simulator: AgentWorkflowSimulator
    ) -> None:
        """Workflow should execute tool calls and log them."""
        await workflow_simulator.run("Find information about LangGraph")
        assert len(workflow_simulator.execution_log) > 0

    @pytest.mark.asyncio
    async def test_workflow_returns_all_steps(
        self, workflow_simulator: AgentWorkflowSimulator
    ) -> None:
        """Result should contain all execution steps."""
        result = await workflow_simulator.run("Test task")
        assert "steps" in result
        assert len(result["steps"]) > 0
        step_types = [s["type"] for s in result["steps"]]
        assert "plan" in step_types

    @pytest.mark.asyncio
    async def test_workflow_handles_missing_tool_gracefully(
        self, mock_llm: AsyncMock
    ) -> None:
        """Workflow should skip tool calls for unregistered tools."""
        # Override mock to return plan with non-existent tool
        mock_llm.return_value = "synthesized answer"
        simulator = AgentWorkflowSimulator(
            llm_fn=mock_llm,
            tools={},  # No tools registered
        )
        result = await simulator.run("Task requiring tools")
        # Should not crash, but no tool calls executed
        assert result["success"] is True
        tool_call_steps = [s for s in result["steps"] if s["type"] == "tool_call"]
        assert len(tool_call_steps) == 0

    @pytest.mark.asyncio
    async def test_workflow_captures_error(self, mock_llm: AsyncMock) -> None:
        """Workflow should capture and report errors gracefully."""
        mock_llm.side_effect = RuntimeError("LLM API unavailable")
        simulator = AgentWorkflowSimulator(llm_fn=mock_llm, tools={})
        result = await simulator.run("Any task")
        assert result["success"] is False
        assert result["error"] is not None
        assert "LLM API unavailable" in result["error"]

    @pytest.mark.asyncio
    async def test_multi_step_workflow_calls_llm_multiple_times(
        self, mock_llm: AsyncMock, workflow_simulator: AgentWorkflowSimulator
    ) -> None:
        """Multi-step workflow should invoke LLM for planning and synthesis."""
        await workflow_simulator.run("Complex research task")
        assert mock_llm.call_count >= 2  # At minimum: plan + synthesize


class TestMemoryIntegration:
    """Integration tests for memory across workflow steps."""

    @pytest.mark.asyncio
    async def test_session_memory_persists_across_turns(self) -> None:
        """Session memory should retain data across multiple interactions."""
        from capabilities.memory.memory_manager import MemoryManager

        memory = MemoryManager(namespace="test_session")
        session_id = "test_sess_001"

        # Turn 1: Store data
        memory.set_session(session_id, "user_name", "Alice")
        memory.set_session(session_id, "topic", "AI Frameworks")

        # Turn 2: Retrieve data
        assert memory.get_session(session_id, "user_name") == "Alice"
        assert memory.get_session(session_id, "topic") == "AI Frameworks"

    @pytest.mark.asyncio
    async def test_episodic_memory_enables_context_recall(self) -> None:
        """Episodic memory should allow retrieving relevant past context."""
        from capabilities.memory.memory_manager import MemoryManager

        memory = MemoryManager(namespace="test_episodic")

        memory.save_episode("User asked about LangGraph multi-agent features", importance=0.9)
        memory.save_episode("User explored CrewAI role-based agents", importance=0.8)
        memory.save_episode("User asked about the weather", importance=0.3)

        results = memory.search_episodes("multi-agent frameworks", top_k=2)
        assert len(results) > 0
        # Most relevant episodes should be returned first
        contents = [ep.content for ep in results]
        assert any("LangGraph" in c or "CrewAI" in c for c in contents)

    def test_working_memory_cleared_between_tasks(self) -> None:
        """Working memory should be cleared between independent tasks."""
        from capabilities.memory.memory_manager import MemoryManager

        memory = MemoryManager(namespace="test_working")
        memory.set_working("task", "Task 1")
        memory.set_working("progress", "50%")
        assert memory.get_working("task") == "Task 1"

        memory.clear_working()
        assert memory.get_working("task") is None
        assert memory.get_working("progress") is None


class TestRAGIntegration:
    """Integration tests for RAG pipeline components."""

    def test_document_ingestion_and_retrieval(self) -> None:
        """Documents should be retrievable after ingestion."""
        from capabilities.rag.vector_store import Document, VectorStoreManager

        store = VectorStoreManager(backend="chroma")

        docs = [
            Document(
                content="LangGraph is a framework for stateful agent workflows.",
                metadata={"source": "test", "category": "framework"},
            ),
            Document(
                content="Python is a popular programming language for AI.",
                metadata={"source": "test", "category": "language"},
            ),
        ]

        ids = store.add_documents(docs)
        assert len(ids) == 2
        assert store.count == 2

        results = store.search("agent workflow framework", k=1)
        assert len(results) > 0
        assert "LangGraph" in results[0].document.content

    def test_chunking_followed_by_indexing(self) -> None:
        """Documents should be chunkable and then indexable."""
        from capabilities.rag.chunking_strategies import RecursiveChunker
        from capabilities.rag.vector_store import Document, VectorStoreManager

        text = (
            "Artificial intelligence has transformed software development. "
            "Modern AI systems use neural networks for pattern recognition. "
            "Agent frameworks enable autonomous task execution. "
            "RAG pipelines combine retrieval with language generation. "
        )

        chunker = RecursiveChunker(chunk_size=100, overlap=20)
        chunks = chunker.chunk(text, metadata={"source": "test.txt"})
        assert len(chunks) > 0

        store = VectorStoreManager(backend="chroma")
        docs = [Document(content=c.content, metadata=c.metadata) for c in chunks]
        ids = store.add_documents(docs)
        assert len(ids) == len(docs)


class TestReasoningIntegration:
    """Integration tests for reasoning engines."""

    @pytest.mark.asyncio
    async def test_cot_produces_structured_output(self) -> None:
        """CoT should produce a result with reasoning steps and an answer."""
        from capabilities.reasoning.reasoning_engine import ChainOfThoughtEngine

        engine = ChainOfThoughtEngine()  # Uses mock LLM
        result = await engine.reason("What is 2 + 2?")

        assert isinstance(result.answer, str)
        assert len(result.answer) > 0
        assert result.strategy == "chain_of_thought"
        assert result.confidence > 0

    @pytest.mark.asyncio
    async def test_react_with_tool_execution(self) -> None:
        """ReAct should execute tools and produce answers."""
        from capabilities.reasoning.reasoning_engine import ReActEngine

        def add(a: int, b: int) -> int:
            return a + b

        engine = ReActEngine()
        result = await engine.reason(
            query="What is 5 + 3?",
            tools={"add": add},
        )

        assert isinstance(result.answer, str)
        assert result.strategy == "react"

    @pytest.mark.asyncio
    async def test_tot_explores_multiple_paths(self) -> None:
        """ToT should explore branching paths."""
        from capabilities.reasoning.reasoning_engine import TreeOfThoughtEngine

        engine = TreeOfThoughtEngine(branching_factor=2, max_depth=2, beam_width=2)
        result = await engine.reason("Plan a trip to Paris")

        assert isinstance(result.answer, str)
        assert result.strategy == "tree_of_thought"
        # Should have explored multiple nodes
        assert result.metadata.get("total_nodes_explored", 0) > 0
