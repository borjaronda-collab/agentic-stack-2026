# System Architecture

This document describes the architecture of the Agentic Stack 2026 — how components fit together and how to extend the system.

## High-Level Overview

```
┌────────────────────────────────────────────────────────────────────┐
│                         CLIENT LAYER                               │
│   REST API  │  Streamlit UI  │  CLI  │  Webhooks  │  SDK           │
└──────────────────────────────┬─────────────────────────────────────┘
                               │ HTTP / WebSocket
┌──────────────────────────────▼─────────────────────────────────────┐
│                         GATEWAY LAYER                              │
│   Auth  │  Rate Limiting  │  Request Routing  │  Correlation IDs   │
└──────────────────────────────┬─────────────────────────────────────┘
                               │
┌──────────────────────────────▼─────────────────────────────────────┐
│                         AGENT LAYER                                │
│                                                                    │
│   ┌──────────────┐   ┌──────────────┐   ┌──────────────┐          │
│   │  LangGraph   │   │   CrewAI     │   │  LlamaIndex  │          │
│   │  Stateful    │   │  Role-based  │   │  RAG-first   │          │
│   └──────┬───────┘   └──────┬───────┘   └──────┬───────┘          │
│          │                  │                  │                   │
│   ┌──────▼───────┐   ┌──────▼───────┐   ┌──────▼───────┐          │
│   │   AutoGen    │   │ Semantic     │   │ OpenAI SDK   │          │
│   │ Conversat'nl │   │  Kernel      │   │ Native tools │          │
│   └──────────────┘   └──────────────┘   └──────────────┘          │
└──────────────────────────────┬─────────────────────────────────────┘
                               │
┌──────────────────────────────▼─────────────────────────────────────┐
│                      CAPABILITY LAYER                              │
│                                                                    │
│  ┌─────────┐  ┌─────────┐  ┌─────────┐  ┌─────────┐  ┌────────┐  │
│  │   RAG   │  │  Memory │  │   MCP   │  │   KAG   │  │  CAG   │  │
│  │  Vector │  │ Redis/  │  │  Tools  │  │  Graph  │  │ Dialog │  │
│  │  Store  │  │ Postgres│  │Registry │  │  DB     │  │  State │  │
│  └────┬────┘  └────┬────┘  └────┬────┘  └────┬────┘  └───┬────┘  │
└───────┼────────────┼────────────┼────────────┼────────────┼───────┘
        │            │            │            │            │
┌───────▼────────────▼────────────▼────────────▼────────────▼───────┐
│                      DATA LAYER                                    │
│   PostgreSQL  │  Redis  │  ChromaDB/FAISS  │  Neo4j  │  S3/GCS    │
└──────────────────────────────┬─────────────────────────────────────┘
                               │
┌──────────────────────────────▼─────────────────────────────────────┐
│                   OBSERVABILITY LAYER                              │
│                                                                    │
│   Structured Logging  │  OpenTelemetry Traces  │  Prometheus       │
│   (structlog + JSON)  │  (Jaeger / Zipkin)     │  Metrics          │
│                       │                        │                   │
│   Grafana Dashboards  │  Alert Manager         │  Cost Tracker     │
└────────────────────────────────────────────────────────────────────┘
```

## Component Deep Dives

### Agent Layer

Agents are the core compute units. Each framework implementation lives in `frameworks/` and exposes a common interface:

```python
class BaseAgent:
    async def invoke(self, input: AgentInput) -> AgentOutput: ...
    async def stream(self, input: AgentInput) -> AsyncIterator[AgentChunk]: ...
    def get_state(self) -> AgentState: ...
```

#### State Management

LangGraph agents use a typed `StateGraph`:

```
  ┌────────┐     ┌────────────┐     ┌──────────┐
  │ START  │────▶│  Planner   │────▶│  Router  │
  └────────┘     └────────────┘     └──────────┘
                                         │
                        ┌────────────────┼──────────────────┐
                        ▼                ▼                  ▼
                   ┌─────────┐    ┌──────────┐       ┌──────────┐
                   │Web Search│   │Code Exec │       │Summarize │
                   └─────────┘    └──────────┘       └──────────┘
                        │                │                  │
                        └────────────────┴──────────────────┘
                                         │
                                    ┌────▼────┐
                                    │   END   │
                                    └─────────┘
```

### Capability Layer

#### RAG Pipeline

```
  Document Ingestion
         │
    ┌────▼────┐
    │ Chunker │  (Fixed / Semantic / Recursive)
    └────┬────┘
         │
    ┌────▼────────┐
    │  Embedder   │  (OpenAI / Sentence-Transformers)
    └────┬────────┘
         │
    ┌────▼────────┐
    │ Vector Store│  (ChromaDB / FAISS / Pinecone / Weaviate)
    └─────────────┘

  Query Time
         │
    ┌────▼────┐
    │  Query  │
    │Embedder │
    └────┬────┘
         │
    ┌────▼────────┐     ┌─────────────┐
    │   Retrieve  │────▶│   Rerank    │
    │   Top-K     │     │  (optional) │
    └─────────────┘     └──────┬──────┘
                               │
                        ┌──────▼──────┐
                        │    LLM      │
                        │  Generator  │
                        └─────────────┘
```

#### Memory Architecture

```
  Request
     │
     ├──▶ Working Memory (in-process dict, TTL=session)
     │
     ├──▶ Episodic Memory (Redis, TTL=hours/days)
     │        └── Recent conversation turns
     │
     └──▶ Long-Term Memory (PostgreSQL + pgvector)
              └── Semantic search over past interactions
```

### Observability Layer

Every request generates:

1. **Structured log line** (JSON, includes `correlation_id`, `trace_id`)
2. **OpenTelemetry span** (propagated across services)
3. **Prometheus metric** increments (latency histogram, token counter, error counter)

```
Request ──▶ CorrelationMiddleware ──▶ Agent ──▶ LLM Provider
               │                       │
               ▼                       ▼
         set correlation_id      emit OTEL spans
               │                       │
               ▼                       ▼
         structlog.info(...)    prometheus_client.histogram
```

## Data Flow

### Single Agent Request

```
1. Client sends POST /invoke {"query": "..."}
2. Gateway validates auth, assigns correlation_id
3. Agent framework receives request
4. Agent plan step: calls LLM to generate plan
5. Agent execute step: calls tools (web search, DB, etc.)
6. RAG: retrieves relevant context from vector store
7. Memory: loads recent conversation history
8. LLM generates final response
9. Memory: persists turn to episodic store
10. Response returned with correlation_id header
```

### Multi-Agent Workflow

```
Orchestrator
    │
    ├──▶ ResearchAgent (web search, summarize)
    │         └── returns: {findings: [...]}
    │
    ├──▶ AnalysisAgent (reason over findings)
    │         └── returns: {analysis: "..."}
    │
    └──▶ WriterAgent (generate final output)
              └── returns: {content: "..."}
```

## Deployment Architecture

### Development

```
docker-compose.dev.yml
├── agent (Python, hot reload)
├── postgres (local DB)
└── redis (local cache)
```

### Production (Kubernetes)

```
Ingress (nginx/traefik)
    │
    ├── agent-deployment (N replicas, HPA)
    │       ├── ConfigMap (non-secret config)
    │       └── Secret (API keys, DB passwords)
    │
    ├── postgres-statefulset
    ├── redis-statefulset
    ├── prometheus-deployment
    └── grafana-deployment
```

## Security Considerations

- All secrets stored in Kubernetes Secrets or external vault (HashiCorp Vault, AWS Secrets Manager)
- API keys never logged or traced
- Rate limiting at gateway layer
- Input/output sanitization before LLM calls
- Correlation IDs are UUIDs — never contain PII

## Extending the Stack

### Adding a New Framework

1. Create `frameworks/<name>/starter.py` implementing `BaseAgent`
2. Add `frameworks/<name>/requirements.txt`
3. Write a `frameworks/<name>/README.md`
4. Add integration tests in `testing/integration/`

### Adding a New Capability

1. Create `capabilities/<name>/` module
2. Implement `CapabilityBase` interface
3. Register in `config/settings.py`
4. Add to capability layer diagram above
