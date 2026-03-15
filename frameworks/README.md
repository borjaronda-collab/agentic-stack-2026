# Frameworks Overview

This directory contains starter kits for the leading AI agent frameworks in 2026. Each framework has its own directory with a README, a production-quality starter script, and a `requirements.txt`.

## Available Frameworks

| Framework | Version | Paradigm | Strengths |
|-----------|---------|----------|-----------|
| [LangGraph](langgraph/) | 0.2+ | Graph-based state machines | Complex stateful workflows, human-in-the-loop |
| [CrewAI](crewai/) | 0.63+ | Role-based crews | Task delegation, multi-role collaboration |
| [LlamaIndex](llamaindex/) | 0.11+ | Data-centric pipelines | RAG, document processing, knowledge bases |
| [AutoGen](autogen/) | 0.3+ | Conversational multi-agent | Code execution, debate patterns |
| [Semantic Kernel](semantic_kernel/) | 1.x | Plugin-based enterprise | Microsoft ecosystem, enterprise workflows |
| [OpenAI Agents](openai_agents/) | SDK | Tool-using agents | Simplicity, OpenAI-native, handoffs |
| [Agno](agno/) | Latest | High-performance typed | Speed, type safety, multimodal |
| [PydanticAI](pydantic_ai/) | 0.x | Type-safe structured | Validation, structured outputs, safety |

## Choosing a Framework

```
Need stateful workflows with branching logic?
  → LangGraph

Need role-based task delegation with clear responsibilities?
  → CrewAI

Primarily working with documents and RAG?
  → LlamaIndex

Need conversational multi-agent debate/code execution?
  → AutoGen

Building enterprise workflows in a Microsoft environment?
  → Semantic Kernel

Want simplicity with native OpenAI tool use and handoffs?
  → OpenAI Agents SDK

Need maximum performance with full type safety?
  → Agno

Require strict structured outputs with Pydantic validation?
  → PydanticAI
```

## Quick Comparison

```
Complexity:   LangGraph > AutoGen > CrewAI > Semantic Kernel > LlamaIndex > PydanticAI > Agno > OpenAI Agents
Performance:  Agno > OpenAI Agents > PydanticAI > LangGraph > CrewAI > LlamaIndex > AutoGen > Semantic Kernel
Type Safety:  PydanticAI > Agno > Semantic Kernel > LangGraph > others
Ecosystem:    LlamaIndex > LangGraph > CrewAI > AutoGen > Semantic Kernel > PydanticAI > Agno > OpenAI Agents
```
