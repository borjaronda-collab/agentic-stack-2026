"""
Token counter for multiple LLM providers.
Supports OpenAI, Anthropic, Google, and open-source models.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class TokenCount:
    """Token counts for a single LLM interaction."""

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    model: str

    @property
    def prompt_ratio(self) -> float:
        return self.prompt_tokens / max(self.total_tokens, 1)


class TokenCounter:
    """
    Multi-provider token counter using tiktoken (OpenAI), transformers, or estimation.

    Usage:
        counter = TokenCounter(provider="openai")
        count = counter.count("gpt-4o", prompt="Hello world", completion="Hi there!")
        print(f"Total tokens: {count.total_tokens}")
    """

    PROVIDER_ENCODINGS = {
        "openai": {
            "gpt-4o": "o200k_base",
            "gpt-4o-mini": "o200k_base",
            "gpt-4-turbo": "cl100k_base",
            "gpt-4": "cl100k_base",
            "gpt-3.5-turbo": "cl100k_base",
            "text-embedding-3-small": "cl100k_base",
            "text-embedding-3-large": "cl100k_base",
        }
    }

    # Rough character-to-token ratios for providers without tiktoken
    CHARS_PER_TOKEN = {
        "anthropic": 3.5,
        "google": 4.0,
        "meta": 3.8,
        "mistral": 3.8,
        "default": 4.0,
    }

    def __init__(self, provider: str = "openai") -> None:
        self.provider = provider
        self._tiktoken: Any = None
        self._encoders: dict[str, Any] = {}

        if provider == "openai":
            try:
                import tiktoken
                self._tiktoken = tiktoken
            except ImportError:
                logger.warning("tiktoken not installed; using estimation for OpenAI models")

    def _get_encoder(self, model: str) -> Any:
        """Get or create a tiktoken encoder for the given model."""
        if model not in self._encoders:
            encoding_name = self.PROVIDER_ENCODINGS.get("openai", {}).get(model, "cl100k_base")
            try:
                self._encoders[model] = self._tiktoken.get_encoding(encoding_name)
            except Exception:
                self._encoders[model] = self._tiktoken.get_encoding("cl100k_base")
        return self._encoders[model]

    def count_text(self, text: str, model: str = "gpt-4o") -> int:
        """Count tokens in a text string."""
        if self._tiktoken and self.provider == "openai":
            enc = self._get_encoder(model)
            return len(enc.encode(text))
        chars_per_token = self.CHARS_PER_TOKEN.get(self.provider, self.CHARS_PER_TOKEN["default"])
        return max(1, int(len(text) / chars_per_token))

    def count_messages(self, messages: list[dict[str, str]], model: str = "gpt-4o") -> int:
        """
        Count tokens for a list of OpenAI-format messages.
        Accounts for per-message overhead.
        """
        if self._tiktoken and self.provider == "openai":
            enc = self._get_encoder(model)
            tokens = 3  # reply primer
            for msg in messages:
                tokens += 4  # per-message overhead
                for key, value in msg.items():
                    tokens += len(enc.encode(str(value)))
                    if key == "name":
                        tokens -= 1
            return tokens
        return sum(self.count_text(msg.get("content", ""), model) for msg in messages)

    def count(
        self,
        model: str,
        prompt: str | list[dict[str, str]] | None = None,
        completion: str | None = None,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
    ) -> TokenCount:
        """
        Count tokens for a full LLM interaction.

        Can accept either raw text/messages or pre-computed token counts.
        """
        if prompt_tokens is not None and completion_tokens is not None:
            return TokenCount(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                model=model,
            )

        if isinstance(prompt, list):
            p_tokens = self.count_messages(prompt, model)
        elif isinstance(prompt, str):
            p_tokens = self.count_text(prompt, model)
        else:
            p_tokens = 0

        c_tokens = self.count_text(completion, model) if completion else 0

        return TokenCount(
            prompt_tokens=p_tokens,
            completion_tokens=c_tokens,
            total_tokens=p_tokens + c_tokens,
            model=model,
        )
