# 🤖 Agentic Stack 2026

> A comprehensive, production-ready reference repository for building AI agents with the leading frameworks of 2026.

[![CI](https://github.com/agentic-stack-2026/agentic-stack-2026/actions/workflows/ci.yml/badge.svg)](https://github.com/agentic-stack-2026/agentic-stack-2026/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Overview

Agentic Stack 2026 is a curated collection of starter kits, capability modules, testing utilities, monitoring integrations, and deployment blueprints for building production-grade AI agent systems. It covers the full spectrum — from single-agent RAG pipelines to complex multi-agent workflows — using the most battle-tested frameworks available today.

---

## 📁 Directory Structure

```
agentic-stack-2026/
├── frameworks/              # Framework-specific starter kits
│   ├── langgraph/           # LangGraph stateful multi-agent graphs
│   ├── crewai/              # CrewAI role-based agent crews
│   ├── llamaindex/          # LlamaIndex RAG & agentic pipelines
│   ├── autogen/             # AutoGen conversational agents
│   ├── semantic_kernel/     # Microsoft Semantic Kernel
│   ├── openai_agents/       # OpenAI Agents SDK
│   ├── agno/                # Agno high-performance agents
│   └── pydantic_ai/         # PydanticAI type-safe agents
│
├── capabilities/            # Reusable agent capability modules
│   ├── rag/                 # Retrieval-Augmented Generation
│   ├── mcp/                 # Model Context Protocol tools
│   ├── cag/                 # Conversational Agentic Generation
│   ├── kag/                 # Knowledge-Augmented Generation
│   ├── memory/              # Agent memory backends
│   └── reasoning/           # Reasoning engines (CoT, ReAct, ToT)
│
├── testing/                 # Testing patterns and utilities
│   ├── unit/                # Unit tests for agents and tools
│   ├── integration/         # Integration test patterns
│   ├── evaluation/          # Agent evaluation metrics
│   ├── prompt_testing/      # Prompt A/B testing
│   └── benchmarking/        # Agent benchmarking tools
│
├── monitoring/              # Observability stack
│   ├── logging/             # Structured logging
│   ├── tracing/             # OpenTelemetry distributed tracing
│   ├── metrics/             # Prometheus & OTEL metrics
│   ├── alerts/              # Alert rules
│   ├── dashboards/          # Grafana dashboards
│   └── performance/         # Performance profiling
│
├── advanced/                # Advanced patterns
│   ├── sql_optimization/    # SQL generation & optimization
│   ├── observability/       # Distributed tracing patterns
│   ├── benchmarking/        # Load testing
│   └── cost_analysis/       # Token & cost tracking
│
├── deployment/              # Deployment configurations
│   ├── docker/              # Docker & compose files
│   ├── kubernetes/          # K8s manifests
│   ├── github_actions/      # CI/CD workflows
│   ├── environments/        # Environment configs
│   └── migrations/          # DB migrations
│
├── examples/                # End-to-end example agents
│   ├── research_agent/      # Web research agent
│   ├── multi_agent_workflow/# Multi-agent orchestration
│   ├── rag_agent/           # RAG-powered agent
│   ├── tool_using_agent/    # Tool-using agent
│   └── conversation_agent/  # Conversational agent
│
├── docs/                    # Documentation
├── config/                  # Shared configuration & schemas
└── ui/                      # Monitoring dashboards & debug UI
```

---

## ⚡ Quick Start

### Prerequisites

- Python 3.11+
- Docker & Docker Compose
- An OpenAI API key (or compatible provider)

### 1. Clone & Install

```bash
git clone https://github.com/agentic-stack-2026/agentic-stack-2026.git
cd agentic-stack-2026

# Create a virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install base dev dependencies
pip install -e ".[dev]"
```

### 2. Configure Environment

```bash
cp deployment/environments/.env.example .env
# Edit .env with your API keys and settings
```

### 3. Run a Framework Starter

```bash
# LangGraph example
cd frameworks/langgraph
pip install -r requirements.txt
python starter.py

# CrewAI example
cd frameworks/crewai
pip install -r requirements.txt
python starter.py
```

### 4. Start Full Stack (Docker)

```bash
cd deployment/docker
docker-compose up -d
# Agent API: http://localhost:8000
# Grafana:   http://localhost:3000
# Prometheus: http://localhost:9090
```

---

## 🔍 Framework Comparison

| Framework | Best For | Multi-Agent | Streaming | Type Safety | Persistence |
|-----------|----------|:-----------:|:---------:|:-----------:|:-----------:|
| **LangGraph** | Complex stateful workflows | ✅ | ✅ | Partial | ✅ |
| **CrewAI** | Role-based task delegation | ✅ | ✅ | Partial | ✅ |
| **LlamaIndex** | RAG & data pipelines | ✅ | ✅ | Partial | ✅ |
| **AutoGen** | Conversational multi-agent | ✅ | ✅ | Partial | ✅ |
| **Semantic Kernel** | Enterprise / Microsoft stack | ✅ | ✅ | ✅ | ✅ |
| **OpenAI Agents** | Simple tool-using agents | ✅ | ✅ | Partial | ❌ |
| **Agno** | High-performance typed agents | ✅ | ✅ | ✅ | ✅ |
| **PydanticAI** | Type-safe structured outputs | ✅ | ✅ | ✅ | Partial |

See [`docs/framework_comparison.md`](docs/framework_comparison.md) for detailed analysis.

---

## 🏗️ Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                        Agent Layer                          │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐   │
│  │LangGraph │  │  CrewAI  │  │LlamaIndex│  │  AutoGen │   │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘  └────┬─────┘   │
└───────┼──────────────┼──────────────┼──────────────┼────────┘
        │              │              │              │
┌───────▼──────────────▼──────────────▼──────────────▼────────┐
│                    Capability Layer                          │
│         RAG │ Memory │ MCP Tools │ Reasoning │ KAG          │
└─────────────────────────────┬───────────────────────────────┘
                              │
┌─────────────────────────────▼───────────────────────────────┐
│                  Observability Layer                         │
│         Logging │ Tracing │ Metrics │ Alerts │ Dashboards   │
└─────────────────────────────────────────────────────────────┘
```

---

## 🧪 Testing

```bash
# Run all tests
pytest testing/ -v

# Run with coverage
pytest testing/ --cov=. --cov-report=html

# Run only unit tests
pytest testing/unit/ -v

# Run evaluation suite
pytest testing/evaluation/ -v
```

---

## 📚 Documentation

| Document | Description |
|----------|-------------|
| [Architecture](docs/architecture.md) | System design & diagrams |
| [Setup Guide](docs/setup.md) | Full installation guide |
| [Framework Comparison](docs/framework_comparison.md) | Detailed framework analysis |
| [Best Practices](docs/best_practices.md) | Production best practices |
| [Troubleshooting](docs/troubleshooting.md) | Common issues & solutions |
| [API Reference](docs/api_reference.md) | API documentation |

---

## 🤝 Contributing

We welcome contributions! Please follow these steps:

1. Fork the repository
2. Create a feature branch: `git checkout -b feat/my-feature`
3. Make your changes with tests
4. Run the test suite: `pytest testing/`
5. Run linting: `ruff check . && mypy .`
6. Submit a pull request

See [CONTRIBUTING.md](CONTRIBUTING.md) for detailed guidelines.

---

## 📜 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgements

Built with ❤️ using [LangGraph](https://langchain-ai.github.io/langgraph/), [CrewAI](https://crewai.com), [LlamaIndex](https://llamaindex.ai), [AutoGen](https://microsoft.github.io/autogen/), [Semantic Kernel](https://learn.microsoft.com/en-us/semantic-kernel/), [OpenAI Agents SDK](https://platform.openai.com/docs/assistants), [Agno](https://agno.com), and [PydanticAI](https://ai.pydantic.dev).