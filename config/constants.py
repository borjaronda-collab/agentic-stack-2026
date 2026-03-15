"""Constants for Agentic Stack 2026."""

from __future__ import annotations

# LLM defaults
DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_TOKENS = 4096
MAX_CONTEXT_WINDOW = 128000

# Agent limits
MAX_AGENT_ITERATIONS = 20
MAX_TOOL_CALLS_PER_TURN = 10
DEFAULT_SESSION_TTL_SECONDS = 3600
MAX_CONVERSATION_HISTORY = 50

# RAG defaults
DEFAULT_CHUNK_SIZE = 512
DEFAULT_CHUNK_OVERLAP = 50
DEFAULT_TOP_K = 5
MIN_RELEVANCE_SCORE = 0.5

# Memory
WORKING_MEMORY_MAX_ITEMS = 100
EPISODIC_MEMORY_MAX_ITEMS = 10000
LONG_TERM_MEMORY_MAX_KEYS = 50000

# Monitoring
DEFAULT_METRICS_PORT = 8001
DEFAULT_LOG_LEVEL = "INFO"
TRACE_SAMPLE_RATE = 1.0  # 100% in dev, reduce in prod

# HTTP
REQUEST_TIMEOUT_SECONDS = 60.0
MAX_RETRIES = 3
RETRY_BACKOFF_BASE = 2.0
RETRY_JITTER_MAX = 1.0

# Cost estimates (USD per 1M tokens, rough 2025 estimates)
MODEL_COSTS: dict[str, dict[str, float]] = {
    "gpt-4o": {"input": 5.0, "output": 15.0},
    "gpt-4o-mini": {"input": 0.15, "output": 0.6},
    "claude-3-5-sonnet": {"input": 3.0, "output": 15.0},
    "claude-3-haiku": {"input": 0.25, "output": 1.25},
    "gemini-1.5-pro": {"input": 1.25, "output": 5.0},
    "gemini-1.5-flash": {"input": 0.075, "output": 0.3},
}

# Supported frameworks
SUPPORTED_FRAMEWORKS = [
    "langgraph", "crewai", "llamaindex", "autogen",
    "semantic_kernel", "openai_agents", "agno", "pydantic_ai",
]

# Error messages
ERR_EMPTY_QUERY = "Query cannot be empty"
ERR_SESSION_NOT_FOUND = "Session not found"
ERR_TOOL_NOT_FOUND = "Tool not registered"
ERR_LLM_TIMEOUT = "LLM request timed out"
ERR_CONTEXT_TOO_LONG = "Context exceeds maximum length"
