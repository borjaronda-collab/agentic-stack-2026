# Troubleshooting Guide

Common issues and solutions for Agentic Stack 2026.

---

## Installation Issues

### `ModuleNotFoundError: No module named 'langchain'`

**Cause:** Framework dependencies not installed.

**Fix:**
```bash
pip install -r frameworks/langgraph/requirements.txt
# or for all frameworks:
for f in frameworks/*/requirements.txt; do pip install -r "$f"; done
```

### `ERROR: Could not find a version that satisfies the requirement langgraph>=0.3`

**Cause:** Old pip or Python version.

**Fix:**
```bash
pip install --upgrade pip
python --version  # must be 3.11+
```

### Dependency conflicts between frameworks

**Fix:** Use separate virtual environments per framework:
```bash
python -m venv .venv-langgraph
source .venv-langgraph/bin/activate
pip install -r frameworks/langgraph/requirements.txt
```

---

## API Key Issues

### `AuthenticationError: No API key provided`

**Fix:**
```bash
export OPENAI_API_KEY=sk-...
# or add to .env file:
echo 'OPENAI_API_KEY=sk-...' >> .env
```

### `RateLimitError: Rate limit reached`

**Cause:** Too many requests per minute.

**Fix:** The framework includes automatic retry. For persistent issues:
```python
# Reduce concurrency
MAX_CONCURRENT_AGENTS=3

# Or add explicit delays
import time
time.sleep(1)  # between requests
```

### `InvalidRequestError: The model 'gpt-4' does not exist`

**Cause:** Model name typo or no access to model.

**Fix:** Check available models:
```python
from openai import OpenAI
client = OpenAI()
models = client.models.list()
print([m.id for m in models.data if "gpt" in m.id])
```

---

## Database Issues

### `Connection refused` to PostgreSQL

**Fix:**
```bash
# Check if postgres is running
docker-compose ps

# Start postgres
docker-compose up -d postgres

# Check logs
docker-compose logs postgres
```

### `relation "agent_sessions" does not exist`

**Cause:** Migrations not run.

**Fix:**
```bash
psql $DATABASE_URL < deployment/migrations/001_initial.sql
```

### `too many connections`

**Fix:** Increase pool size or add connection timeout:
```python
engine = create_async_engine(
    DATABASE_URL,
    pool_size=5,  # reduce if hitting limits
    max_overflow=10,
    pool_timeout=30,
)
```

---

## Redis Issues

### `ConnectionError: Error 111 connecting to localhost:6379`

**Fix:**
```bash
# Start Redis
docker-compose up -d redis
# or
redis-server --daemonize yes

# Test connection
redis-cli ping  # should return PONG
```

### `ResponseError: WRONGTYPE Operation against a key holding the wrong kind of value`

**Cause:** Key type mismatch (e.g., string vs hash).

**Fix:** Clear the conflicting key:
```bash
redis-cli DEL <conflicting-key>
```

---

## LangGraph Issues

### `RecursionError: maximum recursion depth exceeded`

**Cause:** Cycle in the graph without a termination condition.

**Fix:** Add a step counter and explicit termination:
```python
class AgentState(TypedDict):
    messages: list
    step_count: int  # Add this

def should_continue(state: AgentState) -> str:
    if state["step_count"] >= 10:  # hard limit
        return "end"
    if state["messages"][-1].type == "tool":
        return "tools"
    return "end"
```

### `KeyError: 'messages'` in graph nodes

**Cause:** State key not initialized.

**Fix:** Always provide defaults:
```python
graph = StateGraph(AgentState)
# Or initialize state with defaults:
initial_state = {"messages": [], "step_count": 0}
```

---

## CrewAI Issues

### `PydanticValidationError: field required`

**Cause:** Missing required Agent fields.

**Fix:** All fields are required:
```python
agent = Agent(
    role="Researcher",          # required
    goal="Find accurate info",  # required
    backstory="...",            # required
    verbose=True,               # optional
)
```

### Crew runs infinitely

**Cause:** No `max_iter` set.

**Fix:**
```python
agent = Agent(..., max_iter=5)
# or
crew = Crew(..., max_rpm=10)  # requests per minute limit
```

---

## Memory Issues

### `Out of memory` when loading large documents

**Fix:** Use streaming loading and chunking:
```python
# Bad — loads everything into RAM
docs = load_all_documents()

# Good — stream and chunk
for doc in stream_documents(batch_size=100):
    index.insert(doc)
```

### Embeddings taking too long

**Fix:** Use batch embedding:
```python
# Bad — one by one
embeddings = [embed(text) for text in texts]

# Good — batch
embeddings = embed_batch(texts, batch_size=100)
```

---

## Docker Issues

### `port is already allocated`

**Fix:**
```bash
# Find what's using the port
lsof -i :5432

# Change port in docker-compose.yml:
ports:
  - "5433:5432"  # use 5433 externally
```

### Container exits immediately

**Fix:**
```bash
# Check logs
docker-compose logs <service-name>

# Common causes:
# 1. Missing env vars → check .env file
# 2. Port conflict → change ports
# 3. Volume permission → fix with chmod
```

---

## Performance Issues

### High latency (>5s per request)

**Checklist:**
1. ☐ Using async everywhere? (`await agent.ainvoke(...)`)
2. ☐ Caching enabled? (embeddings, query results)
3. ☐ Using streaming? (reduces perceived latency)
4. ☐ Model selection appropriate? (gpt-4o-mini for simple tasks)
5. ☐ Context window too large? (trim unnecessary history)
6. ☐ Too many sequential tool calls? (parallelize where possible)

### Memory leak in long-running agent

**Fix:**
```python
# Clear history periodically
if len(state["messages"]) > 50:
    # Keep system message + last 10 turns
    state["messages"] = [state["messages"][0]] + state["messages"][-20:]
```

---

## Logging & Debugging

### Enable debug logging

```bash
export LOG_LEVEL=DEBUG
# or in code:
import logging
logging.basicConfig(level=logging.DEBUG)
```

### Trace a specific request

```python
from advanced.observability.correlation import set_correlation_id

# Set a known ID for easier log tracing
set_correlation_id("debug-request-001")
result = await agent.invoke(query)
# Now grep logs for "debug-request-001"
```

### LangSmith tracing (LangGraph)

```bash
export LANGCHAIN_TRACING_V2=true
export LANGCHAIN_API_KEY=ls__...
export LANGCHAIN_PROJECT=agentic-stack-debug
```

---

## Getting Help

1. Check this troubleshooting guide
2. Search [GitHub Issues](https://github.com/your-org/agentic-stack-2026/issues)
3. Check framework-specific docs:
   - [LangGraph Docs](https://langchain-ai.github.io/langgraph/)
   - [CrewAI Docs](https://docs.crewai.com/)
   - [LlamaIndex Docs](https://docs.llamaindex.ai/)
4. Open a new issue with:
   - Error message and full traceback
   - Python version (`python --version`)
   - Framework version (`pip show langgraph`)
   - Minimal reproducible example
