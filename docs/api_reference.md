# API Reference

Auto-generated and hand-curated API documentation for Agentic Stack 2026.

---

## `config.settings`

### `Settings`

Pydantic BaseSettings class loaded from environment variables and `.env` files.

```python
from config.settings import Settings
settings = Settings()
```

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `environment` | `str` | `"development"` | Runtime environment |
| `openai_api_key` | `SecretStr` | — | OpenAI API key |
| `anthropic_api_key` | `SecretStr \| None` | `None` | Anthropic key |
| `database_url` | `str` | `"sqlite:///agents.db"` | DB connection string |
| `redis_url` | `str` | `"redis://localhost:6379/0"` | Redis connection |
| `default_model` | `str` | `"gpt-4o"` | Default LLM model |
| `max_tokens` | `int` | `4096` | Max tokens per call |
| `log_level` | `str` | `"INFO"` | Logging level |

---

## `config.schemas`

### `AgentInput`

```python
from config.schemas import AgentInput

input = AgentInput(
    query="What is quantum computing?",
    session_id="session-abc",
    context={"user_name": "Alice"},
)
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `query` | `str` | Yes | User query |
| `session_id` | `str` | No | Session identifier |
| `context` | `dict` | No | Additional context |
| `max_tokens` | `int` | No | Override max tokens |

### `AgentOutput`

```python
from config.schemas import AgentOutput
```

| Field | Type | Description |
|-------|------|-------------|
| `answer` | `str` | Agent's response |
| `sources` | `list[Source]` | Supporting sources |
| `confidence` | `float` | 0.0–1.0 confidence |
| `metadata` | `dict` | Additional metadata |
| `tool_calls` | `list[ToolCall]` | Tools invoked |

### `ToolDefinition`

```python
from config.schemas import ToolDefinition

tool = ToolDefinition(
    name="web_search",
    description="Search the web for current information",
    parameters={
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search query"},
        },
        "required": ["query"],
    },
)
```

---

## `config.utils`

### `retry_with_backoff`

Decorator for async functions with exponential backoff retry.

```python
from config.utils import retry_with_backoff

@retry_with_backoff(max_retries=3, base_delay=1.0, max_delay=60.0)
async def call_llm(prompt: str) -> str:
    ...
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `max_retries` | `int` | `3` | Max retry attempts |
| `base_delay` | `float` | `1.0` | Initial delay in seconds |
| `max_delay` | `float` | `60.0` | Max delay in seconds |
| `exceptions` | `tuple` | `(Exception,)` | Exceptions to catch |

### `RateLimiter`

Token-bucket rate limiter.

```python
from config.utils import RateLimiter

limiter = RateLimiter(max_calls=100, window_seconds=60)
if limiter.allow(user_id):
    # process request
```

---

## `capabilities.rag.vector_store`

### `VectorStore`

```python
from capabilities.rag.vector_store import VectorStore

store = VectorStore(backend="chroma", collection="my-docs")
await store.ingest(documents)
results = await store.search("quantum entanglement", top_k=5)
```

### Methods

| Method | Signature | Description |
|--------|-----------|-------------|
| `ingest` | `(docs: list[Document]) -> None` | Add documents |
| `search` | `(query: str, top_k: int) -> list[SearchResult]` | Semantic search |
| `delete` | `(doc_id: str) -> None` | Remove document |
| `clear` | `() -> None` | Clear all documents |

---

## `capabilities.memory.memory_manager`

### `MemoryManager`

```python
from capabilities.memory.memory_manager import MemoryManager

memory = MemoryManager(backend="redis", session_id="abc")
await memory.save_turn(user_message, assistant_message)
history = await memory.get_history(last_n=10)
```

### Methods

| Method | Signature | Description |
|--------|-----------|-------------|
| `save_turn` | `(user: str, assistant: str) -> None` | Persist a conversation turn |
| `get_history` | `(last_n: int) -> list[Turn]` | Retrieve recent history |
| `search` | `(query: str) -> list[Turn]` | Semantic search over memory |
| `clear` | `() -> None` | Clear session memory |

---

## `advanced.cost_analysis.cost_tracker`

### `CostTracker`

```python
from advanced.cost_analysis.cost_tracker import CostTracker

tracker = CostTracker(budget_usd=100.0)
tracker.record(token_count, session_id="session-1")
summary = tracker.summary()
```

### `CostTracker.calculate_cost`

```python
cost = CostTracker.calculate_cost(
    model="gpt-4o",
    prompt_tokens=1000,
    completion_tokens=200,
)
# Returns: 0.00450 (USD)
```

### Pricing Reference

| Model | Input ($/1M) | Output ($/1M) |
|-------|-------------|--------------|
| gpt-4o | $2.50 | $10.00 |
| gpt-4o-mini | $0.15 | $0.60 |
| claude-3-5-sonnet | $3.00 | $15.00 |
| gemini-1.5-pro | $1.25 | $5.00 |

---

## `monitoring.logging.logger`

### `get_logger`

```python
from monitoring.logging.logger import get_logger

log = get_logger(__name__)
log.info("Processing request", user_id=user_id, query_len=len(query))
```

Produces structured JSON:
```json
{
  "timestamp": "2025-01-15T10:30:00Z",
  "level": "info",
  "event": "Processing request",
  "user_id": "user-123",
  "query_len": 42,
  "correlation_id": "abc-123",
  "logger": "mymodule"
}
```

---

## `advanced.observability.distributed_tracer`

### `DistributedTracer`

```python
from advanced.observability.distributed_tracer import DistributedTracer

tracer = DistributedTracer(service_name="agent-service")

with tracer.start_span("llm_call", attributes={"model": "gpt-4o"}) as span:
    result = await llm.invoke(prompt)
    span.set_attribute("tokens", result.usage.total_tokens)
```

### `@tracer.trace` decorator

```python
@tracer.trace(name="process_query")
async def process_query(query: str) -> str:
    ...
```

---

## Environment Variables

See [deployment/environments/.env.example](../deployment/environments/.env.example) for the complete list.

Key variables:

```bash
OPENAI_API_KEY=sk-...
DATABASE_URL=postgresql://user:pass@localhost/agents
REDIS_URL=redis://localhost:6379/0
LOG_LEVEL=INFO
ENVIRONMENT=production
DEFAULT_MODEL=gpt-4o
MAX_TOKENS=4096
MAX_CONCURRENT_AGENTS=10
ENABLE_TRACING=true
OTLP_ENDPOINT=http://localhost:4317
```
