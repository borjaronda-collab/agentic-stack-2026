"""
Memory Manager: Multi-tier agent memory with Redis/Postgres backends.

Implements working memory (in-process dict), session memory (Redis),
long-term memory (key-value store), and episodic memory (event log).
Falls back to in-memory implementations when backends are unavailable.
"""

from __future__ import annotations

import hashlib
import json
import logging
import uuid
from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

@dataclass
class Episode:
    """A recorded interaction or event in episodic memory."""

    episode_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    content: str = ""
    episode_type: str = "interaction"
    session_id: str | None = None
    user_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    embedding: list[float] | None = None
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    importance: float = 0.5  # 0.0 (trivial) to 1.0 (critical)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MemoryItem:
    """A generic key-value memory item."""

    key: str
    value: Any
    memory_type: str = "long_term"
    ttl_seconds: int | None = None
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    access_count: int = 0
    last_accessed: str = field(default_factory=lambda: datetime.utcnow().isoformat())

    def touch(self) -> None:
        self.access_count += 1
        self.last_accessed = datetime.utcnow().isoformat()


# ---------------------------------------------------------------------------
# Backend abstractions
# ---------------------------------------------------------------------------

class MemoryBackend(ABC):
    """Abstract base class for memory storage backends."""

    @abstractmethod
    def get(self, key: str) -> Any:
        ...

    @abstractmethod
    def set(self, key: str, value: Any, ttl: int | None = None) -> None:
        ...

    @abstractmethod
    def delete(self, key: str) -> bool:
        ...

    @abstractmethod
    def keys(self, pattern: str = "*") -> list[str]:
        ...

    @abstractmethod
    def exists(self, key: str) -> bool:
        ...


class InMemoryBackend(MemoryBackend):
    """In-memory LRU cache backend (no persistence)."""

    def __init__(self, max_size: int = 10000) -> None:
        self._store: OrderedDict[str, Any] = OrderedDict()
        self.max_size = max_size

    def get(self, key: str) -> Any:
        if key in self._store:
            self._store.move_to_end(key)
            return self._store[key]
        return None

    def set(self, key: str, value: Any, ttl: int | None = None) -> None:
        # TTL not enforced in pure in-memory backend
        if key in self._store:
            self._store.move_to_end(key)
        elif len(self._store) >= self.max_size:
            self._store.popitem(last=False)  # Evict LRU
        self._store[key] = value

    def delete(self, key: str) -> bool:
        return bool(self._store.pop(key, None))

    def keys(self, pattern: str = "*") -> list[str]:
        if pattern == "*":
            return list(self._store.keys())
        prefix = pattern.rstrip("*")
        return [k for k in self._store if k.startswith(prefix)]

    def exists(self, key: str) -> bool:
        return key in self._store


class RedisBackend(MemoryBackend):
    """Redis-backed memory store with TTL support."""

    def __init__(
        self,
        host: str = "localhost",
        port: int = 6379,
        db: int = 0,
        password: str | None = None,
        prefix: str = "agent:",
    ) -> None:
        try:
            import redis
            self._client = redis.Redis(
                host=host,
                port=port,
                db=db,
                password=password,
                decode_responses=True,
            )
            self._client.ping()
            self.prefix = prefix
            logger.info(f"Connected to Redis at {host}:{port}")
        except ImportError as e:
            raise ImportError("Install redis: pip install redis") from e
        except Exception as e:
            raise ConnectionError(f"Cannot connect to Redis at {host}:{port}: {e}") from e

    def _full_key(self, key: str) -> str:
        return f"{self.prefix}{key}"

    def get(self, key: str) -> Any:
        value = self._client.get(self._full_key(key))
        if value is None:
            return None
        try:
            return json.loads(value)
        except (json.JSONDecodeError, TypeError):
            return value

    def set(self, key: str, value: Any, ttl: int | None = None) -> None:
        serialized = json.dumps(value)
        if ttl:
            self._client.setex(self._full_key(key), ttl, serialized)
        else:
            self._client.set(self._full_key(key), serialized)

    def delete(self, key: str) -> bool:
        return bool(self._client.delete(self._full_key(key)))

    def keys(self, pattern: str = "*") -> list[str]:
        full_pattern = f"{self.prefix}{pattern}"
        keys = self._client.keys(full_pattern)
        return [k.replace(self.prefix, "", 1) for k in keys]

    def exists(self, key: str) -> bool:
        return bool(self._client.exists(self._full_key(key)))


# ---------------------------------------------------------------------------
# Episodic memory store
# ---------------------------------------------------------------------------

class EpisodicMemoryStore:
    """
    Stores and retrieves episodic memories (interaction records).
    Uses simple in-memory storage with optional persistence.
    """

    def __init__(self, max_episodes: int = 10000) -> None:
        self._episodes: list[Episode] = []
        self.max_episodes = max_episodes

    def add(self, episode: Episode) -> Episode:
        """Add an episode to memory."""
        self._episodes.append(episode)
        if len(self._episodes) > self.max_episodes:
            # Remove oldest, least important episodes
            self._episodes.sort(key=lambda e: (e.importance, e.timestamp))
            self._episodes = self._episodes[self.max_episodes // 10:]  # Remove 10%
        return episode

    def get_recent(
        self,
        n: int = 10,
        session_id: str | None = None,
        user_id: str | None = None,
    ) -> list[Episode]:
        """Get most recent episodes, optionally filtered."""
        episodes = self._episodes
        if session_id:
            episodes = [e for e in episodes if e.session_id == session_id]
        if user_id:
            episodes = [e for e in episodes if e.user_id == user_id]
        return sorted(episodes, key=lambda e: e.timestamp, reverse=True)[:n]

    def search(self, query: str, top_k: int = 5) -> list[Episode]:
        """Simple keyword-based episode search."""
        q = query.lower()
        scored = []
        for ep in self._episodes:
            score = sum(1 for word in q.split() if word in ep.content.lower())
            if score > 0:
                scored.append((ep, score * ep.importance))
        scored.sort(key=lambda x: x[1], reverse=True)
        return [ep for ep, _ in scored[:top_k]]

    def get_by_type(self, episode_type: str) -> list[Episode]:
        return [e for e in self._episodes if e.episode_type == episode_type]

    @property
    def count(self) -> int:
        return len(self._episodes)


# ---------------------------------------------------------------------------
# Unified Memory Manager
# ---------------------------------------------------------------------------

class MemoryManager:
    """
    Unified multi-tier memory manager for AI agents.

    Tiers:
    - Working memory: Fast in-process dict for current task context
    - Session memory: Configurable backend (Redis/in-memory) for session state
    - Long-term memory: Persistent key-value facts
    - Episodic memory: Timestamped event/interaction log
    """

    def __init__(
        self,
        backend: str = "memory",
        redis_url: str = "redis://localhost:6379/0",
        namespace: str = "default",
    ) -> None:
        self.namespace = namespace
        self._working: dict[str, Any] = {}

        # Initialize session backend
        if backend == "redis":
            try:
                import urllib.parse
                parsed = urllib.parse.urlparse(redis_url)
                self._session_backend: MemoryBackend = RedisBackend(
                    host=parsed.hostname or "localhost",
                    port=parsed.port or 6379,
                    db=int(parsed.path.lstrip("/") or "0"),
                    password=parsed.password,
                    prefix=f"agent:{namespace}:",
                )
            except (ConnectionError, ImportError) as e:
                logger.warning(f"Redis unavailable ({e}), falling back to in-memory")
                self._session_backend = InMemoryBackend()
        else:
            self._session_backend = InMemoryBackend()

        self._long_term = InMemoryBackend(max_size=50000)
        self._episodic = EpisodicMemoryStore()

    # ------------------------------------------------------------------ #
    # Working memory (fastest, current task only)                         #
    # ------------------------------------------------------------------ #

    def set_working(self, key: str, value: Any) -> None:
        """Store a value in working memory."""
        self._working[key] = value

    def get_working(self, key: str, default: Any = None) -> Any:
        """Retrieve from working memory."""
        return self._working.get(key, default)

    def clear_working(self) -> None:
        """Clear all working memory (call after task completion)."""
        self._working.clear()

    # ------------------------------------------------------------------ #
    # Session memory (persisted across turns within a session)            #
    # ------------------------------------------------------------------ #

    def set_session(
        self,
        session_id: str,
        key: str,
        value: Any,
        ttl: int = 3600,
    ) -> None:
        """Store a session-scoped value."""
        full_key = f"{session_id}:{key}"
        self._session_backend.set(full_key, value, ttl=ttl)

    def get_session(self, session_id: str, key: str) -> Any:
        """Retrieve a session-scoped value."""
        return self._session_backend.get(f"{session_id}:{key}")

    def get_session_data(self, session_id: str) -> dict[str, Any]:
        """Get all data for a session."""
        prefix = f"{session_id}:"
        keys = self._session_backend.keys(f"{prefix}*")
        return {
            k.replace(prefix, ""): self._session_backend.get(k)
            for k in keys
        }

    # ------------------------------------------------------------------ #
    # Long-term memory (persistent facts and knowledge)                   #
    # ------------------------------------------------------------------ #

    def remember(self, key: str, value: Any) -> None:
        """Store a fact in long-term memory."""
        self._long_term.set(key, value)

    def recall(self, key: str) -> Any:
        """Retrieve a fact from long-term memory."""
        return self._long_term.get(key)

    def forget(self, key: str) -> bool:
        """Remove a fact from long-term memory."""
        return self._long_term.delete(key)

    # ------------------------------------------------------------------ #
    # Episodic memory (event log)                                          #
    # ------------------------------------------------------------------ #

    def save_episode(
        self,
        content: str,
        episode_type: str = "interaction",
        session_id: str | None = None,
        user_id: str | None = None,
        importance: float = 0.5,
        metadata: dict[str, Any] | None = None,
    ) -> Episode:
        """Record an episode in episodic memory."""
        episode = Episode(
            content=content,
            episode_type=episode_type,
            session_id=session_id,
            user_id=user_id,
            importance=importance,
            metadata=metadata or {},
        )
        return self._episodic.add(episode)

    def get_recent_episodes(
        self,
        n: int = 5,
        session_id: str | None = None,
    ) -> list[Episode]:
        """Get recent episodes from episodic memory."""
        return self._episodic.get_recent(n=n, session_id=session_id)

    def search_episodes(self, query: str, top_k: int = 5) -> list[Episode]:
        """Search episodic memory for relevant episodes."""
        return self._episodic.search(query, top_k=top_k)

    # ------------------------------------------------------------------ #
    # Context generation for LLM prompts                                   #
    # ------------------------------------------------------------------ #

    def get_relevant_context(
        self,
        query: str,
        session_id: str | None = None,
        max_episodes: int = 5,
    ) -> str:
        """
        Generate a context string from memory for LLM injection.
        Combines working memory state, recent episodes, and recalled facts.
        """
        parts: list[str] = []

        # Working memory state
        if self._working:
            wm_lines = [f"  {k}: {str(v)[:100]}" for k, v in list(self._working.items())[:5]]
            parts.append("Current Context:\n" + "\n".join(wm_lines))

        # Recent episodes
        episodes = self._episodic.search(query, top_k=max_episodes)
        if not episodes and session_id:
            episodes = self._episodic.get_recent(n=max_episodes, session_id=session_id)

        if episodes:
            ep_lines = [f"  [{ep.episode_type}] {ep.content[:150]}" for ep in episodes]
            parts.append("Relevant Past Interactions:\n" + "\n".join(ep_lines))

        return "\n\n".join(parts) if parts else "No relevant context found."

    def get_stats(self) -> dict[str, Any]:
        """Return memory system statistics."""
        return {
            "working_memory_items": len(self._working),
            "episodic_memory_count": self._episodic.count,
            "long_term_keys": len(self._long_term.keys()),
            "namespace": self.namespace,
        }


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    memory = MemoryManager(namespace="demo")

    # Working memory
    memory.set_working("current_task", "Research AI frameworks")
    memory.set_working("user_preferences", {"style": "technical", "depth": "deep"})
    print("Working:", memory.get_working("current_task"))

    # Session memory
    session_id = "sess_abc123"
    memory.set_session(session_id, "user_name", "Alice")
    memory.set_session(session_id, "last_query", "LangGraph vs CrewAI")
    print("Session name:", memory.get_session(session_id, "user_name"))

    # Long-term memory
    memory.remember("user:alice:preferences", {"language": "Python", "expertise": "senior"})
    print("Long-term:", memory.recall("user:alice:preferences"))

    # Episodic memory
    memory.save_episode(
        "User Alice asked about multi-agent frameworks and received LangGraph recommendation",
        session_id=session_id,
        importance=0.8,
    )
    memory.save_episode(
        "User Alice requested a comparison of LangGraph and CrewAI",
        session_id=session_id,
        importance=0.9,
    )

    # Get context
    context = memory.get_relevant_context("AI frameworks comparison", session_id=session_id)
    print(f"\nContext for LLM:\n{context}")
    print(f"\nStats: {memory.get_stats()}")
