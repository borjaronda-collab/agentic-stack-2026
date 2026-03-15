"""
Conversational Agent — PydanticAI-based stateful chatbot with memory.

Maintains conversation history, user preferences, and provides
personalized responses with type-safe outputs.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import uuid
from datetime import datetime
from typing import Any

logger = logging.getLogger(__name__)

try:
    from pydantic import BaseModel, Field
    from pydantic_ai import Agent, RunContext
    _PYDANTIC_AI_AVAILABLE = True
except ImportError:
    _PYDANTIC_AI_AVAILABLE = False
    logger.warning("PydanticAI not installed. Run: pip install pydantic-ai")

try:
    from pydantic import BaseModel, Field
    _PYDANTIC_AVAILABLE = True
except ImportError:
    _PYDANTIC_AVAILABLE = False


# ─── Data Models ─────────────────────────────────────────────────────────────

class ConversationTurn(BaseModel):
    """A single conversation turn."""
    role: str  # "user" or "assistant"
    content: str
    timestamp: datetime = Field(default_factory=datetime.now)


class UserProfile(BaseModel):
    """Persistent user profile and preferences."""
    user_id: str
    name: str | None = None
    preferred_language: str = "English"
    topics_of_interest: list[str] = Field(default_factory=list)
    conversation_style: str = "friendly"  # "formal", "friendly", "technical"
    fact_count: int = 0


class ConversationState(BaseModel):
    """Full conversation state including history and profile."""
    session_id: str
    user_profile: UserProfile
    turns: list[ConversationTurn] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.now)
    last_active: datetime = Field(default_factory=datetime.now)

    def add_turn(self, role: str, content: str) -> None:
        self.turns.append(ConversationTurn(role=role, content=content))
        self.last_active = datetime.now()

    def get_recent_history(self, n: int = 10) -> list[ConversationTurn]:
        return self.turns[-n:]

    def format_history(self, n: int = 10) -> str:
        recent = self.get_recent_history(n)
        if not recent:
            return "No previous conversation."
        lines = []
        for turn in recent:
            prefix = "User" if turn.role == "user" else "Assistant"
            lines.append(f"{prefix}: {turn.content}")
        return "\n".join(lines)


class AgentResponse(BaseModel):
    """Structured agent response."""
    message: str = Field(description="The assistant's response message")
    detected_intent: str = Field(description="Detected user intent (question, request, chitchat, feedback)")
    sentiment: str = Field(description="User sentiment (positive, neutral, negative)")
    should_update_profile: bool = Field(description="Whether to update user profile based on this message")
    profile_updates: dict[str, Any] = Field(default_factory=dict, description="Profile fields to update")


# ─── In-memory session store ──────────────────────────────────────────────────

class SessionStore:
    """Simple in-memory session store. Replace with Redis for production."""

    def __init__(self) -> None:
        self._sessions: dict[str, ConversationState] = {}

    def get_or_create(self, session_id: str) -> ConversationState:
        if session_id not in self._sessions:
            self._sessions[session_id] = ConversationState(
                session_id=session_id,
                user_profile=UserProfile(user_id=session_id),
            )
        return self._sessions[session_id]

    def save(self, state: ConversationState) -> None:
        self._sessions[state.session_id] = state


SESSION_STORE = SessionStore()


# ─── Agent ────────────────────────────────────────────────────────────────────

if _PYDANTIC_AI_AVAILABLE:
    conversation_agent = Agent(
        "openai:gpt-4o",
        result_type=AgentResponse,
        system_prompt=(
            "You are a helpful, personable conversational assistant. "
            "You remember previous parts of the conversation and personalize your responses. "
            "Be warm and engaging. Adapt your communication style to the user's preferences. "
            "For the detected_intent field, choose from: question, request, chitchat, feedback, other. "
            "For sentiment, choose from: positive, neutral, negative. "
            "If you detect the user's name, interests, or preferences, set should_update_profile=true "
            "and include the updates in profile_updates."
        ),
    )

    class ConversationalAgent:
        """
        Stateful conversational agent with memory and profile tracking.
        """

        def __init__(self, session_id: str | None = None) -> None:
            self.session_id = session_id or str(uuid.uuid4())
            self._state = SESSION_STORE.get_or_create(self.session_id)

        async def chat(self, user_message: str) -> str:
            """Process a user message and return the agent's response."""
            history = self._state.format_history(n=10)
            profile = self._state.user_profile

            context = (
                f"Conversation history:\n{history}\n\n"
                f"User profile: name={profile.name}, "
                f"style={profile.conversation_style}, "
                f"interests={profile.topics_of_interest}"
            )

            prompt = f"{context}\n\nCurrent message: {user_message}"

            self._state.add_turn("user", user_message)

            result = await conversation_agent.run(prompt)
            response = result.data

            # Update user profile if needed
            if response.should_update_profile and response.profile_updates:
                self._apply_profile_updates(response.profile_updates)

            self._state.add_turn("assistant", response.message)
            SESSION_STORE.save(self._state)

            logger.debug(
                "Intent: %s, Sentiment: %s",
                response.detected_intent,
                response.sentiment,
            )
            return response.message

        def _apply_profile_updates(self, updates: dict[str, Any]) -> None:
            profile = self._state.user_profile
            if "name" in updates:
                profile.name = updates["name"]
            if "topics_of_interest" in updates:
                new_topics = updates["topics_of_interest"]
                if isinstance(new_topics, list):
                    profile.topics_of_interest = list(
                        set(profile.topics_of_interest + new_topics)
                    )
            if "conversation_style" in updates:
                profile.conversation_style = updates["conversation_style"]

        def get_session_summary(self) -> dict[str, Any]:
            return {
                "session_id": self.session_id,
                "turns": len(self._state.turns),
                "user_profile": self._state.user_profile.model_dump(),
                "started_at": self._state.created_at.isoformat(),
            }

    async def run_conversation_demo() -> None:
        """Demo an interactive conversation."""
        agent = ConversationalAgent()
        print("🗣️  Conversational Agent Demo")
        print("=" * 60)
        print("Type 'quit' to exit, 'summary' for session info\n")

        sample_conversation = [
            "Hi! My name is Alex and I'm really interested in machine learning.",
            "Can you explain how transformer models work?",
            "That's interesting! What about attention mechanisms specifically?",
            "I prefer more technical explanations by the way.",
            "What are the latest developments in LLMs for 2025?",
        ]

        for message in sample_conversation:
            print(f"You: {message}")
            response = await agent.chat(message)
            print(f"Agent: {response}\n")

        print("\n--- Session Summary ---")
        summary = agent.get_session_summary()
        print(json.dumps(summary, indent=2))

else:
    async def run_conversation_demo() -> None:
        print("ERROR: PydanticAI not installed.")
        print("Install with: pip install pydantic-ai")


if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        print("⚠️  OPENAI_API_KEY not set.")
        import sys
        sys.exit(1)
    asyncio.run(run_conversation_demo())
