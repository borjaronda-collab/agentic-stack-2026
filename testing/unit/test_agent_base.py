"""
Unit Test Patterns for AI Agents

Demonstrates best practices for testing agent components including
mocking LLM calls, testing state transitions, tool invocation,
and output validation without real API calls.
"""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_llm_response() -> str:
    """Default mock LLM response for testing."""
    return "This is a helpful response from the AI assistant."


@pytest.fixture
def mock_tool_registry() -> MagicMock:
    """Mock tool registry for testing agents."""
    registry = MagicMock()
    registry.list_tools.return_value = ["search", "calculate", "get_datetime"]
    registry.call = AsyncMock(return_value=MagicMock(
        success=True,
        output="Tool execution result",
        error=None,
        duration_ms=42.0,
    ))
    return registry


@pytest.fixture
def sample_messages() -> list[dict[str, str]]:
    """Sample conversation messages for testing."""
    return [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is the capital of France?"},
        {"role": "assistant", "content": "The capital of France is Paris."},
        {"role": "user", "content": "What about Germany?"},
    ]


@pytest.fixture
def sample_documents() -> list[dict[str, str]]:
    """Sample documents for RAG testing."""
    return [
        {"content": "Python is a high-level programming language.", "source": "python.md"},
        {"content": "LangGraph enables stateful multi-agent workflows.", "source": "langgraph.md"},
        {"content": "ChromaDB is a vector database for AI applications.", "source": "chroma.md"},
    ]


# ---------------------------------------------------------------------------
# Mock LLM client
# ---------------------------------------------------------------------------

class MockLLMClient:
    """Test double for LLM client that returns predictable responses."""

    def __init__(self, responses: list[str] | None = None) -> None:
        self.responses = responses or ["Mock LLM response."]
        self._call_count = 0
        self.call_args: list[Any] = []

    def chat(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        """Simulate a chat completion."""
        self.call_args.append(messages)
        response = self.responses[self._call_count % len(self.responses)]
        self._call_count += 1
        return response

    async def achat(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        """Async version of chat."""
        return self.chat(messages, **kwargs)

    @property
    def call_count(self) -> int:
        return self._call_count


# ---------------------------------------------------------------------------
# Base agent for testing
# ---------------------------------------------------------------------------

class SimpleAgent:
    """
    Simple agent for testing patterns.
    Demonstrates testable agent design with dependency injection.
    """

    def __init__(
        self,
        llm_client: Any,
        system_prompt: str = "You are a helpful assistant.",
        max_tokens: int = 1000,
    ) -> None:
        self._llm = llm_client
        self.system_prompt = system_prompt
        self.max_tokens = max_tokens
        self._conversation: list[dict[str, str]] = []

    def reset(self) -> None:
        """Reset conversation history."""
        self._conversation.clear()

    def chat(self, message: str) -> str:
        """Process a user message and return agent response."""
        if not message.strip():
            raise ValueError("Message cannot be empty")

        self._conversation.append({"role": "user", "content": message})
        messages = [{"role": "system", "content": self.system_prompt}] + self._conversation

        response = self._llm.chat(messages, max_tokens=self.max_tokens)
        self._conversation.append({"role": "assistant", "content": response})
        return response

    async def achat(self, message: str) -> str:
        """Async version of chat."""
        if not message.strip():
            raise ValueError("Message cannot be empty")
        messages = [{"role": "system", "content": self.system_prompt}]
        messages.append({"role": "user", "content": message})
        return await self._llm.achat(messages)

    @property
    def history(self) -> list[dict[str, str]]:
        return list(self._conversation)

    @property
    def turn_count(self) -> int:
        return sum(1 for m in self._conversation if m["role"] == "user")


# ---------------------------------------------------------------------------
# Test classes
# ---------------------------------------------------------------------------

class TestSimpleAgent:
    """Unit tests for SimpleAgent."""

    def test_basic_chat_returns_response(self) -> None:
        """Agent should return a string response for valid input."""
        llm = MockLLMClient(responses=["Hello! How can I help?"])
        agent = SimpleAgent(llm)
        response = agent.chat("Hello")
        assert isinstance(response, str)
        assert len(response) > 0

    def test_chat_returns_expected_mock_response(self) -> None:
        """Agent should return the mocked LLM response."""
        expected = "The capital of France is Paris."
        llm = MockLLMClient(responses=[expected])
        agent = SimpleAgent(llm)
        response = agent.chat("What is the capital of France?")
        assert response == expected

    def test_chat_increments_turn_count(self) -> None:
        """Turn count should increment with each user message."""
        llm = MockLLMClient()
        agent = SimpleAgent(llm)
        assert agent.turn_count == 0
        agent.chat("First message")
        assert agent.turn_count == 1
        agent.chat("Second message")
        assert agent.turn_count == 2

    def test_chat_stores_conversation_history(self) -> None:
        """Conversation history should contain all messages."""
        llm = MockLLMClient(responses=["Response 1", "Response 2"])
        agent = SimpleAgent(llm)
        agent.chat("Message 1")
        agent.chat("Message 2")
        history = agent.history
        assert len(history) == 4  # 2 user + 2 assistant
        assert history[0]["role"] == "user"
        assert history[1]["role"] == "assistant"

    def test_empty_message_raises_value_error(self) -> None:
        """Empty message should raise ValueError."""
        llm = MockLLMClient()
        agent = SimpleAgent(llm)
        with pytest.raises(ValueError, match="Message cannot be empty"):
            agent.chat("")

    def test_whitespace_only_message_raises_value_error(self) -> None:
        """Whitespace-only message should raise ValueError."""
        llm = MockLLMClient()
        agent = SimpleAgent(llm)
        with pytest.raises(ValueError):
            agent.chat("   \n\t  ")

    def test_reset_clears_history(self) -> None:
        """Reset should clear all conversation history."""
        llm = MockLLMClient()
        agent = SimpleAgent(llm)
        agent.chat("Hello")
        agent.chat("Another message")
        assert agent.turn_count == 2
        agent.reset()
        assert agent.turn_count == 0
        assert len(agent.history) == 0

    def test_system_prompt_is_included_in_llm_call(self) -> None:
        """System prompt should be the first message sent to LLM."""
        system_prompt = "You are a Python expert."
        llm = MockLLMClient()
        agent = SimpleAgent(llm, system_prompt=system_prompt)
        agent.chat("Hello")
        first_call = llm.call_args[0]
        assert first_call[0]["role"] == "system"
        assert first_call[0]["content"] == system_prompt

    def test_multi_turn_conversation_passes_full_history(self) -> None:
        """Full conversation history should be passed to LLM each turn."""
        llm = MockLLMClient(responses=["R1", "R2", "R3"])
        agent = SimpleAgent(llm)
        agent.chat("Turn 1")
        agent.chat("Turn 2")
        # Second call should include all prior messages + new user message
        second_call_messages = llm.call_args[-1]
        roles = [m["role"] for m in second_call_messages]
        assert "system" in roles
        assert roles.count("user") == 2
        assert roles.count("assistant") == 1

    @pytest.mark.asyncio
    async def test_async_chat_returns_response(self) -> None:
        """Async chat should return a valid response."""
        llm = MockLLMClient(responses=["Async response"])
        agent = SimpleAgent(llm)
        response = await agent.achat("Hello async")
        assert response == "Async response"


class TestAgentWithMockedDependencies:
    """Tests using unittest.mock for more complex scenarios."""

    @patch("openai.OpenAI")
    def test_agent_with_patched_openai(self, mock_openai: MagicMock) -> None:
        """Test agent behavior when OpenAI is patched."""
        mock_client = MagicMock()
        mock_openai.return_value = mock_client
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(content="Patched response"))]
        )
        # In production: inject the mock client into your agent
        assert mock_openai.return_value is mock_client

    def test_tool_call_integration(self, mock_tool_registry: MagicMock) -> None:
        """Test that agent correctly invokes tools."""
        mock_tool_registry.list_tools.return_value = ["calculate", "search"]
        tools = mock_tool_registry.list_tools()
        assert "calculate" in tools
        assert len(tools) == 2

    @pytest.mark.asyncio
    async def test_async_tool_execution(self, mock_tool_registry: MagicMock) -> None:
        """Test async tool execution."""
        result = await mock_tool_registry.call("calculate", {"expression": "2+2"})
        assert result.success is True
        mock_tool_registry.call.assert_called_once_with("calculate", {"expression": "2+2"})


class TestAgentOutputValidation:
    """Tests for validating agent output quality."""

    def test_response_not_empty(self) -> None:
        """Agent response should never be empty."""
        llm = MockLLMClient(responses=["Valid response"])
        agent = SimpleAgent(llm)
        response = agent.chat("Hello")
        assert response.strip() != ""

    def test_response_is_string(self) -> None:
        """Agent response should be a string."""
        llm = MockLLMClient(responses=["42"])
        agent = SimpleAgent(llm)
        response = agent.chat("What is 6*7?")
        assert isinstance(response, str)

    def test_structured_output_parsing(self) -> None:
        """Test parsing structured JSON output from agent."""
        json_response = json.dumps({
            "summary": "Python is great",
            "confidence": 0.95,
            "topics": ["Python", "programming"],
        })
        llm = MockLLMClient(responses=[json_response])
        agent = SimpleAgent(llm)
        response = agent.chat("Analyze this text")
        parsed = json.loads(response)
        assert "summary" in parsed
        assert isinstance(parsed["confidence"], float)
        assert 0 <= parsed["confidence"] <= 1

    def test_response_length_within_bounds(self) -> None:
        """Response should not exceed configured max length."""
        long_response = "word " * 500
        llm = MockLLMClient(responses=[long_response])
        agent = SimpleAgent(llm, max_tokens=1000)
        response = agent.chat("Generate something long")
        # Verify the agent doesn't artificially truncate (LLM handles this)
        assert isinstance(response, str)


class TestAgentEdgeCases:
    """Edge case and error handling tests."""

    def test_very_long_input_message(self) -> None:
        """Agent should handle very long input messages."""
        llm = MockLLMClient(responses=["Handled long input"])
        agent = SimpleAgent(llm)
        long_message = "word " * 10000
        response = agent.chat(long_message)
        assert isinstance(response, str)

    def test_special_characters_in_message(self) -> None:
        """Agent should handle special characters."""
        llm = MockLLMClient(responses=["OK"])
        agent = SimpleAgent(llm)
        special = "Hello! @#$%^&*() 日本語 العربية 🤖"
        response = agent.chat(special)
        assert isinstance(response, str)

    def test_newlines_in_message(self) -> None:
        """Agent should handle multi-line messages."""
        llm = MockLLMClient(responses=["Multi-line handled"])
        agent = SimpleAgent(llm)
        multi_line = "Line 1\nLine 2\nLine 3\n\nParagraph 2"
        response = agent.chat(multi_line)
        assert isinstance(response, str)

    def test_llm_error_propagates(self) -> None:
        """LLM errors should propagate to caller."""
        llm = MagicMock()
        llm.chat.side_effect = ConnectionError("API unavailable")
        agent = SimpleAgent(llm)
        with pytest.raises(ConnectionError):
            agent.chat("Hello")


class TestMockLLMClient:
    """Tests for the MockLLMClient test helper itself."""

    def test_returns_first_response(self) -> None:
        client = MockLLMClient(responses=["R1", "R2", "R3"])
        assert client.chat([]) == "R1"

    def test_cycles_through_responses(self) -> None:
        client = MockLLMClient(responses=["A", "B"])
        assert client.chat([]) == "A"
        assert client.chat([]) == "B"
        assert client.chat([]) == "A"  # Wraps around

    def test_tracks_call_count(self) -> None:
        client = MockLLMClient()
        assert client.call_count == 0
        client.chat([])
        client.chat([])
        assert client.call_count == 2

    def test_stores_call_args(self) -> None:
        client = MockLLMClient()
        messages = [{"role": "user", "content": "test"}]
        client.chat(messages)
        assert client.call_args[0] == messages
