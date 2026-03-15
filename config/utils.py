"""
Utilities: Retry logic, rate limiting, token counting, and helpers.
"""

from __future__ import annotations

import asyncio
import functools
import hashlib
import logging
import random
import time
from collections import deque
from typing import Any, Callable, TypeVar

logger = logging.getLogger(__name__)
T = TypeVar("T")


def retry(
    max_attempts: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 60.0,
    exponential_base: float = 2.0,
    jitter: bool = True,
    exceptions: tuple[type[Exception], ...] = (Exception,),
) -> Callable[[Callable[..., T]], Callable[..., T]]:
    """Decorator for retry with exponential backoff and jitter."""
    def decorator(fn: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(fn)
        async def async_wrapper(*args: Any, **kwargs: Any) -> T:
            last_exc: Exception | None = None
            for attempt in range(max_attempts):
                try:
                    return await fn(*args, **kwargs)
                except exceptions as e:
                    last_exc = e
                    if attempt == max_attempts - 1:
                        break
                    delay = min(base_delay * (exponential_base ** attempt), max_delay)
                    if jitter:
                        delay += random.uniform(0, delay * 0.1)
                    logger.warning(f"Attempt {attempt + 1}/{max_attempts} failed: {e}. Retrying in {delay:.1f}s")
                    await asyncio.sleep(delay)
            raise last_exc or RuntimeError("Max retries exceeded")

        @functools.wraps(fn)
        def sync_wrapper(*args: Any, **kwargs: Any) -> T:
            last_exc: Exception | None = None
            for attempt in range(max_attempts):
                try:
                    return fn(*args, **kwargs)
                except exceptions as e:
                    last_exc = e
                    if attempt == max_attempts - 1:
                        break
                    delay = min(base_delay * (exponential_base ** attempt), max_delay)
                    if jitter:
                        delay += random.uniform(0, delay * 0.1)
                    logger.warning(f"Attempt {attempt + 1}/{max_attempts} failed: {e}")
                    time.sleep(delay)
            raise last_exc or RuntimeError("Max retries exceeded")

        return async_wrapper if asyncio.iscoroutinefunction(fn) else sync_wrapper  # type: ignore[return-value]
    return decorator


class RateLimiter:
    """Token bucket rate limiter."""

    def __init__(self, rate: float, burst: int = 1) -> None:
        self.rate = rate
        self.burst = burst
        self._tokens = float(burst)
        self._last_refill = time.monotonic()
        self._lock = asyncio.Lock()

    async def acquire(self, tokens: int = 1) -> None:
        """Wait until tokens are available."""
        async with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_refill
            self._tokens = min(float(self.burst), self._tokens + elapsed * self.rate)
            self._last_refill = now

            if self._tokens < tokens:
                wait = (tokens - self._tokens) / self.rate
                await asyncio.sleep(wait)
                self._tokens = 0
            else:
                self._tokens -= tokens


def estimate_tokens(text: str, model: str = "gpt-4") -> int:
    """Estimate token count (rough: 1 token ≈ 4 chars for English)."""
    return max(1, len(text) // 4)


def truncate_to_tokens(text: str, max_tokens: int, model: str = "gpt-4") -> str:
    """Truncate text to approximately max_tokens."""
    max_chars = max_tokens * 4
    if len(text) <= max_chars:
        return text
    return text[:max_chars - 3] + "..."


def compute_content_hash(content: str) -> str:
    """Compute a short content hash for deduplication."""
    return hashlib.sha256(content.encode()).hexdigest()[:16]


def chunk_list(lst: list[Any], chunk_size: int) -> list[list[Any]]:
    """Split a list into chunks of given size."""
    return [lst[i:i + chunk_size] for i in range(0, len(lst), chunk_size)]


def flatten(nested: list[list[Any]]) -> list[Any]:
    """Flatten a list of lists into a single list."""
    return [item for sublist in nested for item in sublist]


class SimpleCache:
    """LRU cache with TTL support."""

    def __init__(self, max_size: int = 1000, ttl_seconds: float = 300.0) -> None:
        self._cache: dict[str, tuple[Any, float]] = {}
        self._order: deque[str] = deque()
        self.max_size = max_size
        self.ttl = ttl_seconds

    def get(self, key: str) -> Any | None:
        if key not in self._cache:
            return None
        value, expires_at = self._cache[key]
        if time.monotonic() > expires_at:
            del self._cache[key]
            return None
        return value

    def set(self, key: str, value: Any) -> None:
        if key in self._cache:
            self._order.remove(key)
        elif len(self._cache) >= self.max_size:
            oldest = self._order.popleft()
            self._cache.pop(oldest, None)
        self._cache[key] = (value, time.monotonic() + self.ttl)
        self._order.append(key)

    def clear(self) -> None:
        self._cache.clear()
        self._order.clear()

    def cached(self, fn: Callable[..., T]) -> Callable[..., T]:
        """Decorator to cache function results."""
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> T:
            key = compute_content_hash(str(args) + str(sorted(kwargs.items())))
            cached = self.get(key)
            if cached is not None:
                return cached
            result = fn(*args, **kwargs)
            self.set(key, result)
            return result
        return wrapper


if __name__ == "__main__":
    print("Token estimate:", estimate_tokens("Hello, world! This is a test."))
    print("Content hash:", compute_content_hash("test content"))

    cache = SimpleCache(max_size=10, ttl_seconds=60)
    cache.set("key1", "value1")
    print("Cache get:", cache.get("key1"))
    print("Cache miss:", cache.get("nonexistent"))
