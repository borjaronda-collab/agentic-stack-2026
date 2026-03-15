# Best Practices for Production AI Agents

Patterns and recommendations for deploying reliable, scalable, and maintainable AI agents.

---

## 1. Prompt Engineering

### Use system prompts with role clarity

```python
SYSTEM_PROMPT = """You are a research assistant specialized in technology trends.

Your responsibilities:
- Search for accurate, up-to-date information
- Cite sources when possible
- Acknowledge uncertainty
- Never fabricate information

Output format: Always respond in markdown.
"""
```

### Separate instructions from data

```python
# Bad
prompt = f"Summarize this text and also here is the text: {user_text}"

# Good
messages = [
    {"role": "system", "content": "Summarize the provided text concisely."},
    {"role": "user", "content": user_text},
]
```

### Pin model versions

```python
# Bad — behavior may change silently
model = "gpt-4o"

# Good — predictable behavior
model = "gpt-4o-2024-11-20"
```

---

## 2. Reliability & Error Handling

### Always implement retry with exponential backoff

```python
from config.utils import retry_with_backoff

@retry_with_backoff(max_retries=3, base_delay=1.0, exceptions=(RateLimitError,))
async def call_llm(prompt: str) -> str:
    return await llm.ainvoke(prompt)
```

### Set timeouts everywhere

```python
import asyncio

async def safe_agent_call(agent, input_data, timeout: float = 30.0):
    try:
        return await asyncio.wait_for(agent.invoke(input_data), timeout=timeout)
    except asyncio.TimeoutError:
        logger.error("Agent timed out after %.1fs", timeout)
        raise
```

### Validate all LLM outputs

```python
from pydantic import BaseModel, ValidationError

class AgentResponse(BaseModel):
    answer: str
    confidence: float
    sources: list[str]

def parse_response(raw: str) -> AgentResponse:
    try:
        return AgentResponse.model_validate_json(raw)
    except ValidationError as e:
        logger.warning("Invalid response schema: %s", e)
        return AgentResponse(answer=raw, confidence=0.5, sources=[])
```

---

## 3. Security

### Never trust LLM outputs — sanitize before execution

```python
import re

def sanitize_code(code: str) -> str:
    # Remove common injection patterns
    dangerous = ["import os", "subprocess", "eval(", "exec(", "__import__"]
    for pattern in dangerous:
        if pattern in code:
            raise ValueError(f"Dangerous code pattern detected: {pattern}")
    return code
```

### Store secrets in environment variables, never in code

```python
# Bad
api_key = "sk-abc123..."

# Good
import os
api_key = os.environ["OPENAI_API_KEY"]
```

### Implement rate limiting per user

```python
from config.utils import RateLimiter

rate_limiter = RateLimiter(max_calls=10, window_seconds=60)

async def handle_request(user_id: str, query: str):
    if not rate_limiter.allow(user_id):
        raise RateLimitError(f"Rate limit exceeded for user {user_id}")
    return await agent.invoke(query)
```

### Log all agent actions for audit trail

```python
logger.info(
    "agent_action",
    user_id=user_id,
    action="tool_call",
    tool_name=tool_name,
    correlation_id=correlation_id,
    # Never log the tool's input/output if it may contain PII
)
```

---

## 4. Performance

### Use async throughout

```python
# Bad — blocks event loop
def get_context(query):
    return vector_store.search(query)

# Good
async def get_context(query):
    return await vector_store.asearch(query)
```

### Cache expensive operations

```python
from functools import lru_cache
from advanced.sql_optimization.query_cache import QueryCache

# Embedding cache (in-memory, TTL 1 hour)
embedding_cache = QueryCache(backend="redis", ttl=3600)

async def embed(text: str) -> list[float]:
    key = QueryCache.make_key(text)
    cached = embedding_cache.get(key)
    if cached:
        return cached
    embedding = await embedder.embed(text)
    embedding_cache.set(key, embedding)
    return embedding
```

### Stream responses to the user

```python
async def stream_agent_response(query: str):
    async for chunk in agent.astream(query):
        yield chunk.content
        # Flush to client immediately
```

### Connection pooling for databases

```python
from sqlalchemy.ext.asyncio import create_async_engine

engine = create_async_engine(
    DATABASE_URL,
    pool_size=10,
    max_overflow=20,
    pool_pre_ping=True,
    pool_recycle=3600,
)
```

---

## 5. Observability

### Use structured logging with correlation IDs

```python
import structlog
from advanced.observability.correlation import require_correlation_id

log = structlog.get_logger()

async def process_request(query: str):
    correlation_id = require_correlation_id()
    log.info("processing_request", query_length=len(query), correlation_id=correlation_id)
```

### Emit metrics for every LLM call

```python
from monitoring.metrics.prometheus_metrics import AgentMetrics

metrics = AgentMetrics()

@metrics.track_llm_call("gpt-4o")
async def call_llm(prompt):
    return await llm.ainvoke(prompt)
```

### Set up alerts for key thresholds

- P95 latency > 5s
- Error rate > 1%
- Token usage > $X/hour
- Queue depth > N

---

## 6. Testing

### Mock LLM calls in unit tests

```python
from unittest.mock import AsyncMock, patch

async def test_agent_handles_empty_response():
    with patch("myagent.llm") as mock_llm:
        mock_llm.ainvoke = AsyncMock(return_value="")
        result = await agent.invoke("test query")
        assert result.answer != ""  # agent should handle empty gracefully
```

### Use deterministic seeds for reproducibility

```python
# Set temperature=0 for deterministic tests
llm = ChatOpenAI(model="gpt-4o", temperature=0)
```

### Test error paths explicitly

```python
async def test_agent_retry_on_rate_limit():
    call_count = 0

    async def mock_llm(prompt):
        nonlocal call_count
        call_count += 1
        if call_count < 3:
            raise RateLimitError("Rate limited")
        return "Final answer"

    result = await agent_with_retry.invoke("query")
    assert call_count == 3  # Should have retried twice
```

---

## 7. Cost Management

### Track token usage per session

```python
from advanced.cost_analysis.cost_tracker import CostTracker
from advanced.cost_analysis.token_counter import TokenCounter

tracker = CostTracker(budget_usd=100.0)
counter = TokenCounter(provider="openai")

count = counter.count("gpt-4o", prompt=messages, completion=response)
tracker.record(count, session_id=session_id)
```

### Use cheaper models for simple tasks

```python
def select_model(task_complexity: str) -> str:
    return {
        "simple": "gpt-4o-mini",
        "medium": "gpt-4o",
        "complex": "o1-preview",
    }.get(task_complexity, "gpt-4o")
```

### Implement token budgets per request

```python
MAX_CONTEXT_TOKENS = 8000
MAX_OUTPUT_TOKENS = 2000

# Truncate context if too long
if len(context_tokens) > MAX_CONTEXT_TOKENS:
    context = truncate_to_tokens(context, MAX_CONTEXT_TOKENS)
```

---

## 8. Deployment

### Use health checks

```python
@app.get("/health")
async def health():
    return {
        "status": "ok",
        "db": await check_db(),
        "redis": await check_redis(),
        "version": settings.app_version,
    }
```

### Implement graceful shutdown

```python
import signal

async def shutdown(signal_type):
    logger.info("Shutting down gracefully", signal=signal_type.name)
    await agent_pool.drain()  # finish in-progress requests
    await db.close()
    await redis.close()

for sig in (signal.SIGTERM, signal.SIGINT):
    loop.add_signal_handler(sig, lambda s=sig: asyncio.create_task(shutdown(s)))
```

### Use rolling deployments

```yaml
# kubernetes/deployment.yaml
strategy:
  type: RollingUpdate
  rollingUpdate:
    maxSurge: 1
    maxUnavailable: 0
```

### Set resource limits

```yaml
resources:
  requests:
    memory: "512Mi"
    cpu: "250m"
  limits:
    memory: "2Gi"
    cpu: "1000m"
```
