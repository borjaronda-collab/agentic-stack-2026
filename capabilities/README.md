# Agent Capabilities

This directory contains reusable modules for common agent capabilities. Each capability is framework-agnostic and can be integrated with any agent system.

## Available Capabilities

| Capability | Directory | Description |
|-----------|-----------|-------------|
| RAG | [rag/](rag/) | Retrieval-Augmented Generation with vector stores |
| MCP | [mcp/](mcp/) | Model Context Protocol tool integration |
| CAG | [cag/](cag/) | Conversational Agentic Generation |
| KAG | [kag/](kag/) | Knowledge-Augmented Generation with graph reasoning |
| Memory | [memory/](memory/) | Multi-tier agent memory (session, long-term, episodic) |
| Reasoning | [reasoning/](reasoning/) | CoT, ReAct, ToT reasoning engines |

## Architecture

```
┌─────────────────────────────────────────────┐
│              Agent Framework                │
│         (LangGraph / CrewAI / etc.)         │
└─────────────────────┬───────────────────────┘
                      │ uses
┌─────────────────────▼───────────────────────┐
│           Capability Layer                  │
│                                             │
│  ┌────────┐ ┌─────┐ ┌─────┐ ┌──────────┐   │
│  │  RAG   │ │ MCP │ │ CAG │ │ Reasoning│   │
│  └────────┘ └─────┘ └─────┘ └──────────┘   │
│  ┌────────┐ ┌─────┐                         │
│  │  KAG   │ │Mem. │                         │
│  └────────┘ └─────┘                         │
└─────────────────────────────────────────────┘
```

## Quick Start

Each capability directory contains:
- `README.md` - Overview and API documentation
- Python module with the implementation
- `requirements.txt` - Dependencies

Install a specific capability:
```bash
pip install -r capabilities/rag/requirements.txt
```
