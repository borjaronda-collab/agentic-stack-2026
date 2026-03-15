# Framework Comparison Guide

Detailed analysis of the 8 AI agent frameworks included in Agentic Stack 2026.

## Quick Decision Guide

```
Need complex stateful graphs?        → LangGraph
Need role-based team simulation?     → CrewAI
Building RAG / document Q&A?        → LlamaIndex
Need multi-agent conversation?       → AutoGen
Enterprise / Microsoft stack?        → Semantic Kernel
Simplest OpenAI-native agents?      → OpenAI Agents SDK
Need max performance + type safety?  → Agno
Need Pydantic-first structured output? → PydanticAI
```

---

## Feature Matrix

| Feature | LangGraph | CrewAI | LlamaIndex | AutoGen | Semantic Kernel | OpenAI Agents | Agno | PydanticAI |
|---------|:---------:|:------:|:----------:|:-------:|:---------------:|:-------------:|:----:|:----------:|
| Multi-agent | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Streaming | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Tool calling | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Built-in RAG | Partial | Partial | ✅ | Partial | ✅ | ❌ | ✅ | ❌ |
| Persistent memory | ✅ | ✅ | ✅ | ✅ | ✅ | ❌ | ✅ | Partial |
| Type safety | Partial | Partial | Partial | Partial | ✅ | Partial | ✅ | ✅ |
| Async-first | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Human-in-loop | ✅ | ✅ | Partial | ✅ | ✅ | ✅ | ✅ | ❌ |
| Agent handoffs | ✅ | Partial | ✅ | ✅ | ✅ | ✅ | ✅ | ❌ |
| Visual debugging | ✅ | ✅ | Partial | ✅ | Partial | ❌ | ❌ | ❌ |
| LLM-agnostic | ✅ | ✅ | ✅ | ✅ | ✅ | ❌ | ✅ | ✅ |
| Python | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| .NET support | ❌ | ❌ | ❌ | ❌ | ✅ | ❌ | ❌ | ❌ |

---

## Detailed Framework Profiles

### LangGraph

**Maintainer:** LangChain Inc.
**License:** MIT
**First release:** 2024

**Architecture:** Directed graph where nodes are Python functions (agent steps) and edges are transitions. State is a typed TypedDict that flows through the graph.

**Strengths:**
- Best-in-class for complex, conditional workflows
- Full control over agent behavior via graph edges
- Native checkpointing for long-running tasks
- Excellent streaming support
- LangSmith integration for tracing

**Weaknesses:**
- Higher boilerplate than simpler frameworks
- Graph mental model has a learning curve
- Less opinionated — more to configure

**Best use cases:**
- Research agents with multiple tool-use steps
- Workflows requiring conditional branching
- Long-running background agents
- Human-in-the-loop systems

**Performance:** Medium latency (framework overhead ~5-20ms)

```python
# Core pattern
from langgraph.graph import StateGraph
graph = StateGraph(AgentState)
graph.add_node("plan", plan_step)
graph.add_node("execute", execute_step)
graph.add_conditional_edges("plan", route_fn, {"tools": "execute", "end": END})
```

---

### CrewAI

**Maintainer:** CrewAI Inc.
**License:** MIT
**First release:** 2024

**Architecture:** Role-based agents (crew members) with assigned tasks. A Crew orchestrates sequential or hierarchical task execution.

**Strengths:**
- Intuitive role/task mental model
- Very low learning curve
- Built-in memory and caching
- Good documentation and community

**Weaknesses:**
- Less flexible than graph-based approaches
- Can be slow for large crews
- Limited conditional logic

**Best use cases:**
- Content creation pipelines
- Research → analysis → writing workflows
- Simulating team collaboration
- Simple automation tasks

```python
# Core pattern
from crewai import Agent, Task, Crew
researcher = Agent(role="Researcher", goal="...", backstory="...")
task = Task(description="...", agent=researcher)
crew = Crew(agents=[researcher], tasks=[task])
result = crew.kickoff()
```

---

### LlamaIndex

**Maintainer:** LlamaIndex Inc.
**License:** MIT
**First release:** 2022

**Architecture:** Data framework with built-in RAG primitives. Agents are query engines over indexed data.

**Strengths:**
- Best RAG tooling of any framework
- Massive connector ecosystem (100+ data sources)
- Production-proven at scale
- Excellent for document-heavy workloads

**Weaknesses:**
- Not the best for pure conversation agents
- Can be complex for non-RAG use cases
- Heavier dependency footprint

**Best use cases:**
- Document Q&A systems
- Knowledge base agents
- Enterprise search
- Multi-document summarization

```python
# Core pattern
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
docs = SimpleDirectoryReader("data/").load_data()
index = VectorStoreIndex.from_documents(docs)
engine = index.as_query_engine()
response = engine.query("What is the main theme?")
```

---

### AutoGen

**Maintainer:** Microsoft Research
**License:** CC-BY-4.0
**First release:** 2023

**Architecture:** Conversational agents that message each other. AssistantAgent + UserProxyAgent pattern enables human-in-the-loop naturally.

**Strengths:**
- Most natural for dialogue-based multi-agent
- Research-backed (Microsoft)
- Great for code generation workflows
- AutoGen Studio for visual authoring

**Weaknesses:**
- Less structured than graph-based
- Can have runaway conversations
- Requires careful termination conditions

**Best use cases:**
- Code review/generation workflows
- Debate-style reasoning
- Human + AI collaboration
- Iterative problem solving

---

### Semantic Kernel

**Maintainer:** Microsoft
**License:** MIT
**First release:** 2023

**Architecture:** Plugin-based SDK with semantic functions, native functions, and planners. Enterprise-grade with .NET and Python support.

**Strengths:**
- Enterprise feature set (logging, telemetry, auth)
- Both Python and .NET
- Strong plugin ecosystem
- Auto-function-calling planners
- Azure/Microsoft ecosystem integration

**Weaknesses:**
- Heavier and more complex
- Steeper learning curve
- Verbose configuration

**Best use cases:**
- Enterprise Microsoft-stack applications
- Azure OpenAI deployments
- Organizations already using .NET
- Highly regulated environments

---

### OpenAI Agents SDK

**Maintainer:** OpenAI
**License:** MIT
**First release:** 2025

**Architecture:** Native Python SDK for the Assistants API. Agents, threads, tools, and handoffs are first-class primitives.

**Strengths:**
- Simplest possible setup
- Native OpenAI features (file search, code interpreter)
- Agent handoffs built-in
- Very low latency when using OpenAI models

**Weaknesses:**
- OpenAI-only (no other LLM providers)
- Limited custom logic
- No built-in persistence outside Assistants API

**Best use cases:**
- Quick prototyping
- OpenAI-native deployments
- Simple tool-using chatbots

---

### Agno

**Maintainer:** Agno
**License:** Apache 2.0
**First release:** 2024

**Architecture:** High-performance typed agent framework built for speed and correctness. Full Pydantic-powered type system.

**Strengths:**
- Extremely fast (µs agent instantiation)
- Full type safety end-to-end
- Native multi-modal (images, audio, video)
- Built-in knowledge bases and memory
- Beautiful debug UI

**Weaknesses:**
- Newer, smaller community
- Less third-party integrations

**Best use cases:**
- High-throughput production agents
- Type-safe APIs
- Multi-modal agents

---

### PydanticAI

**Maintainer:** Pydantic (Samuel Colvin)
**License:** MIT
**First release:** 2024

**Architecture:** Agent framework built around Pydantic's validation. Agents return fully-validated structured outputs.

**Strengths:**
- Best-in-class output validation
- Familiar Pydantic patterns
- Dependency injection for testing
- Excellent for APIs and microservices

**Weaknesses:**
- Limited multi-agent support
- No built-in memory
- Newer framework

**Best use cases:**
- Production APIs requiring structured outputs
- Data extraction pipelines
- Any Pydantic-heavy codebase

---

## Performance Benchmarks

These are rough estimates based on community benchmarks. Actual performance varies by use case.

| Framework | Cold Start | Request Overhead | Memory (MB) |
|-----------|-----------|------------------|-------------|
| LangGraph | ~200ms | ~10ms | ~80 |
| CrewAI | ~300ms | ~15ms | ~100 |
| LlamaIndex | ~500ms | ~20ms | ~150 |
| AutoGen | ~400ms | ~30ms | ~120 |
| Semantic Kernel | ~600ms | ~25ms | ~200 |
| OpenAI Agents | ~100ms | ~5ms | ~40 |
| Agno | ~10ms | ~1ms | ~30 |
| PydanticAI | ~50ms | ~3ms | ~35 |

---

## Migration Paths

### Moving from LangChain → LangGraph
LangGraph is the natural successor to LangChain agents. Most concepts map directly.

### Moving from CrewAI → LangGraph
For more complex workflows requiring conditional branching.

### Moving from OpenAI Assistants → OpenAI Agents SDK
Direct upgrade path — same provider, cleaner Python API.
