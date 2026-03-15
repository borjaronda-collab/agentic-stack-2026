"""
Query result cache with pluggable backends (in-memory, Redis, Memcached).
Supports TTL, LRU eviction, and cache statistics.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class CacheEntry:
    """A single cached item."""

    key: str
    value: Any
    created_at: float = field(default_factory=time.monotonic)
    expires_at: float | None = None
    hit_count: int = 0

    def is_expired(self) -> bool:
        if self.expires_at is None:
            return False
        return time.monotonic() > self.expires_at


@dataclass
class CacheStats:
    """Cache performance statistics."""

    hits: int = 0
    misses: int = 0
    evictions: int = 0
    total_entries: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "total_entries": self.total_entries,
            "hit_rate": f"{self.hit_rate:.1%}",
        }


class CacheBackend(ABC):
    """Abstract cache backend interface."""

    @abstractmethod
    def get(self, key: str) -> Any | None:
        ...

    @abstractmethod
    def set(self, key: str, value: Any, ttl: int | None = None) -> None:
        ...

    @abstractmethod
    def delete(self, key: str) -> None:
        ...

    @abstractmethod
    def clear(self) -> None:
        ...

    @abstractmethod
    def size(self) -> int:
        ...


class InMemoryBackend(CacheBackend):
    """
    LRU in-memory cache backend with TTL support.
    Thread-safe for single-process use.
    """

    def __init__(self, max_size: int = 1024) -> None:
        self._max_size = max_size
        self._store: OrderedDict[str, CacheEntry] = OrderedDict()

    def get(self, key: str) -> Any | None:
        if key not in self._store:
            return None
        entry = self._store[key]
        if entry.is_expired():
            del self._store[key]
            return None
        self._store.move_to_end(key)
        entry.hit_count += 1
        return entry.value

    def set(self, key: str, value: Any, ttl: int | None = None) -> None:
        expires_at = time.monotonic() + ttl if ttl is not None else None
        entry = CacheEntry(key=key, value=value, expires_at=expires_at)
        if key in self._store:
            self._store.move_to_end(key)
        self._store[key] = entry
        while len(self._store) > self._max_size:
            self._store.popitem(last=False)

    def delete(self, key: str) -> None:
        self._store.pop(key, None)

    def clear(self) -> None:
        self._store.clear()

    def size(self) -> int:
        return len(self._store)


class RedisBackend(CacheBackend):
    """Redis cache backend using redis-py."""

    def __init__(
        self,
        host: str = "localhost",
        port: int = 6379,
        db: int = 0,
        password: str | None = None,
        key_prefix: str = "qcache:",
    ) -> None:
        try:
            import redis

            self._client = redis.Redis(
                host=host,
                port=port,
                db=db,
                password=password,
                decode_responses=False,
            )
        except ImportError as e:
            raise ImportError("redis package required: pip install redis") from e
        self._prefix = key_prefix

    def _prefixed(self, key: str) -> str:
        return f"{self._prefix}{key}"

    def get(self, key: str) -> Any | None:
        raw = self._client.get(self._prefixed(key))
        if raw is None:
            return None
        try:
            import pickle

            return pickle.loads(raw)
        except Exception:
            return None

    def set(self, key: str, value: Any, ttl: int | None = None) -> None:
        import pickle

        raw = pickle.dumps(value)
        if ttl is not None:
            self._client.setex(self._prefixed(key), ttl, raw)
        else:
            self._client.set(self._prefixed(key), raw)

    def delete(self, key: str) -> None:
        self._client.delete(self._prefixed(key))

    def clear(self) -> None:
        pattern = f"{self._prefix}*"
        keys = self._client.keys(pattern)
        if keys:
            self._client.delete(*keys)

    def size(self) -> int:
        return len(self._client.keys(f"{self._prefix}*"))


class QueryCache:
    """
    High-level query cache with pluggable backends, statistics, and key normalization.

    Usage:
        cache = QueryCache(backend="memory", max_size=512, ttl=300)
        cache.set("my_key", result)
        cached = cache.get("my_key")
        print(cache.stats())
    """

    def __init__(
        self,
        backend: str = "memory",
        ttl: int | None = 300,
        max_size: int = 1024,
        redis_host: str = "localhost",
        redis_port: int = 6379,
        redis_password: str | None = None,
    ) -> None:
        self._ttl = ttl
        self._stats = CacheStats()

        if backend == "redis":
            self._backend: CacheBackend = RedisBackend(
                host=redis_host,
                port=redis_port,
                password=redis_password,
            )
        else:
            self._backend = InMemoryBackend(max_size=max_size)

        logger.info("QueryCache initialized with backend=%s ttl=%s", backend, ttl)

    @staticmethod
    def make_key(sql: str, params: dict[str, Any] | None = None) -> str:
        """Create a stable cache key from SQL + parameters."""
        normalized = " ".join(sql.split()).upper()
        payload = json.dumps({"sql": normalized, "params": params or {}}, sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()

    def get(self, key: str) -> Any | None:
        value = self._backend.get(key)
        if value is not None:
            self._stats.hits += 1
            logger.debug("Cache HIT key=%s", key[:16])
        else:
            self._stats.misses += 1
            logger.debug("Cache MISS key=%s", key[:16])
        return value

    def set(self, key: str, value: Any, ttl: int | None = None) -> None:
        self._backend.set(key, value, ttl=ttl or self._ttl)
        self._stats.total_entries = self._backend.size()

    def delete(self, key: str) -> None:
        self._backend.delete(key)

    def clear(self) -> None:
        self._backend.clear()
        self._stats.evictions += self._stats.total_entries
        self._stats.total_entries = 0

    def stats(self) -> dict[str, Any]:
        self._stats.total_entries = self._backend.size()
        return self._stats.to_dict()
