"""
Dialog Manager: Conversational Agentic Generation state and flow management.

Implements a dialog state machine with intent detection, slot filling,
context window management, conversation history, and multi-turn tracking.
"""

from __future__ import annotations

import json
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any


class DialogState(str, Enum):
    """States in the dialog state machine."""

    GREETING = "greeting"
    ACTIVE = "active"
    CLARIFYING = "clarifying"
    CONFIRMING = "confirming"
    EXECUTING = "executing"
    SUMMARIZING = "summarizing"
    ENDING = "ending"
    ERROR = "error"


class MessageRole(str, Enum):
    """Message roles in a conversation."""

    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"
    TOOL = "tool"


@dataclass
class Message:
    """A single conversation message."""

    role: MessageRole
    content: str
    timestamp: datetime = field(default_factory=datetime.utcnow)
    message_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role.value,
            "content": self.content,
            "timestamp": self.timestamp.isoformat(),
            "message_id": self.message_id,
        }


@dataclass
class SlotValue:
    """A filled slot in a dialog."""

    name: str
    value: Any
    confidence: float = 1.0
    source: str = "user"


@dataclass
class DialogContext:
    """Full context for a dialog session."""

    session_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    state: DialogState = DialogState.GREETING
    current_intent: str | None = None
    slots: dict[str, SlotValue] = field(default_factory=dict)
    messages: list[Message] = field(default_factory=list)
    turn_count: int = 0
    user_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)

    def add_message(self, role: MessageRole, content: str, **meta: Any) -> Message:
        msg = Message(role=role, content=content, metadata=meta)
        self.messages.append(msg)
        if role == MessageRole.USER:
            self.turn_count += 1
        self.updated_at = datetime.utcnow()
        return msg

    def get_recent_messages(self, n: int = 10) -> list[Message]:
        return self.messages[-n:]

    def get_messages_for_llm(
        self,
        max_messages: int = 20,
        include_system: bool = True,
    ) -> list[dict[str, str]]:
        """Format messages for LLM API calls."""
        msgs = self.messages[-max_messages:]
        result = []
        for msg in msgs:
            if msg.role == MessageRole.SYSTEM and not include_system:
                continue
            result.append({"role": msg.role.value, "content": msg.content})
        return result

    def fill_slot(self, name: str, value: Any, confidence: float = 1.0) -> None:
        self.slots[name] = SlotValue(name=name, value=value, confidence=confidence)

    def get_slot(self, name: str) -> Any:
        slot = self.slots.get(name)
        return slot.value if slot else None

    def clear_slots(self) -> None:
        self.slots.clear()

    def to_summary(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "state": self.state.value,
            "current_intent": self.current_intent,
            "turn_count": self.turn_count,
            "slots": {k: v.value for k, v in self.slots.items()},
            "message_count": len(self.messages),
            "duration_seconds": (self.updated_at - self.created_at).total_seconds(),
        }


class IntentDetector:
    """Simple keyword-based intent detector (replace with ML model in production)."""

    INTENT_PATTERNS: dict[str, list[str]] = {
        "search": ["search", "find", "look up", "what is", "tell me about", "explain"],
        "create": ["create", "make", "generate", "write", "build", "draft"],
        "analyze": ["analyze", "examine", "review", "assess", "evaluate", "check"],
        "compare": ["compare", "difference", "versus", "vs", "which is better"],
        "summarize": ["summarize", "summary", "brief", "tldr", "overview", "digest"],
        "help": ["help", "how do i", "how to", "guide", "tutorial", "example"],
        "greeting": ["hello", "hi", "hey", "good morning", "good afternoon"],
        "farewell": ["bye", "goodbye", "see you", "thanks", "thank you"],
    }

    def detect(self, text: str) -> tuple[str, float]:
        """Detect intent from text. Returns (intent, confidence)."""
        lower = text.lower()
        scores: dict[str, int] = {}

        for intent, patterns in self.INTENT_PATTERNS.items():
            score = sum(1 for p in patterns if p in lower)
            if score > 0:
                scores[intent] = score

        if not scores:
            return "unknown", 0.0

        best_intent = max(scores, key=lambda k: scores[k])
        max_possible = len(self.INTENT_PATTERNS[best_intent])
        confidence = min(scores[best_intent] / max_possible, 1.0)
        return best_intent, confidence


class DialogManager:
    """
    Manages multi-turn conversational dialog state.

    Tracks sessions, transitions between dialog states,
    detects intents, fills slots, and manages context windows.
    """

    MAX_HISTORY = 50  # Maximum messages to retain per session
    CONTEXT_WINDOW = 20  # Messages to send to LLM

    def __init__(self, system_prompt: str | None = None) -> None:
        self._sessions: dict[str, DialogContext] = {}
        self._session_order: deque[str] = deque(maxlen=1000)
        self._intent_detector = IntentDetector()
        self._system_prompt = system_prompt or (
            "You are a helpful AI assistant. Be concise, accurate, and friendly."
        )

    def create_session(
        self,
        user_id: str | None = None,
        session_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> DialogContext:
        """Create a new dialog session."""
        ctx = DialogContext(
            session_id=session_id or str(uuid.uuid4()),
            user_id=user_id,
            metadata=metadata or {},
        )

        # Add system prompt
        ctx.add_message(MessageRole.SYSTEM, self._system_prompt)

        self._sessions[ctx.session_id] = ctx
        self._session_order.append(ctx.session_id)
        return ctx

    def get_session(self, session_id: str) -> DialogContext | None:
        """Retrieve an existing session."""
        return self._sessions.get(session_id)

    def get_or_create_session(
        self,
        session_id: str,
        user_id: str | None = None,
    ) -> DialogContext:
        """Get an existing session or create a new one."""
        return self._sessions.get(session_id) or self.create_session(
            user_id=user_id,
            session_id=session_id,
        )

    def process_user_input(
        self,
        session_id: str,
        user_input: str,
    ) -> dict[str, Any]:
        """
        Process user input and update dialog state.

        Returns context dict with detected intent, slots, and next state.
        """
        ctx = self.get_or_create_session(session_id)

        # Add user message
        ctx.add_message(MessageRole.USER, user_input)

        # Detect intent
        intent, confidence = self._intent_detector.detect(user_input)
        ctx.current_intent = intent

        # Transition state
        new_state = self._transition(ctx, intent, user_input)
        ctx.state = new_state

        # Trim history if needed
        self._trim_history(ctx)

        return {
            "session_id": ctx.session_id,
            "intent": intent,
            "confidence": confidence,
            "state": new_state.value,
            "turn": ctx.turn_count,
            "messages_for_llm": ctx.get_messages_for_llm(self.CONTEXT_WINDOW),
            "slots": {k: v.value for k, v in ctx.slots.items()},
        }

    def add_assistant_response(
        self,
        session_id: str,
        response: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Add assistant response to the session."""
        ctx = self.get_session(session_id)
        if ctx:
            ctx.add_message(MessageRole.ASSISTANT, response, **(metadata or {}))
            # Transition back to ACTIVE after response
            if ctx.state == DialogState.EXECUTING:
                ctx.state = DialogState.ACTIVE

    def add_tool_result(
        self,
        session_id: str,
        tool_name: str,
        result: Any,
    ) -> None:
        """Add a tool execution result to the conversation."""
        ctx = self.get_session(session_id)
        if ctx:
            content = json.dumps(result) if not isinstance(result, str) else result
            ctx.add_message(
                MessageRole.TOOL,
                content,
                tool_name=tool_name,
            )

    def _transition(
        self,
        ctx: DialogContext,
        intent: str,
        user_input: str,
    ) -> DialogState:
        """Determine next dialog state based on intent and current state."""
        if intent == "greeting":
            return DialogState.ACTIVE
        if intent == "farewell":
            return DialogState.ENDING
        if any(word in user_input.lower() for word in ["clarify", "what do you mean", "i don't understand"]):
            return DialogState.CLARIFYING
        if any(word in user_input.lower() for word in ["yes", "confirm", "proceed", "go ahead"]):
            if ctx.state == DialogState.CONFIRMING:
                return DialogState.EXECUTING
            return DialogState.ACTIVE
        if intent in ("create", "analyze", "search"):
            return DialogState.EXECUTING
        return DialogState.ACTIVE

    def _trim_history(self, ctx: DialogContext) -> None:
        """Keep history within MAX_HISTORY limit, preserving system message."""
        if len(ctx.messages) > self.MAX_HISTORY:
            # Keep system message and most recent messages
            system_msgs = [m for m in ctx.messages if m.role == MessageRole.SYSTEM]
            non_system = [m for m in ctx.messages if m.role != MessageRole.SYSTEM]
            trimmed = non_system[-(self.MAX_HISTORY - len(system_msgs)):]
            ctx.messages = system_msgs + trimmed

    def summarize_session(self, session_id: str) -> str:
        """Generate a text summary of the session."""
        ctx = self.get_session(session_id)
        if not ctx:
            return "Session not found."

        summary = ctx.to_summary()
        return (
            f"Session {summary['session_id'][:8]}... | "
            f"State: {summary['state']} | "
            f"Turns: {summary['turn_count']} | "
            f"Intent: {summary['current_intent']} | "
            f"Duration: {summary['duration_seconds']:.0f}s"
        )

    def delete_session(self, session_id: str) -> bool:
        """Delete a session and its history."""
        if session_id in self._sessions:
            del self._sessions[session_id]
            return True
        return False

    @property
    def active_session_count(self) -> int:
        return len(self._sessions)


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    manager = DialogManager(
        system_prompt="You are a helpful AI assistant specializing in technology topics."
    )

    session = manager.create_session(user_id="user_123")
    print(f"Created session: {session.session_id[:8]}...")

    test_inputs = [
        "Hello! I need some help.",
        "Can you search for information about LangGraph?",
        "Compare LangGraph vs CrewAI for multi-agent systems.",
        "Summarize what you've told me so far.",
        "Thanks, goodbye!",
    ]

    for user_input in test_inputs:
        result = manager.process_user_input(session.session_id, user_input)
        print(f"\n👤 User: {user_input}")
        print(f"🤖 Intent: {result['intent']} ({result['confidence']:.0%}) | State: {result['state']}")

        # Simulate assistant response
        mock_response = f"I understand you want to {result['intent']}. Let me help with that."
        manager.add_assistant_response(session.session_id, mock_response)

    print(f"\nSession summary: {manager.summarize_session(session.session_id)}")
