# OpenAI Agents SDK

The OpenAI Agents SDK provides a lightweight, first-party way to build tool-using agents with the OpenAI API. It supports function tools, handoffs between agents, guardrails, and streaming.

## Key Concepts

- **Agent**: A configured assistant with tools and instructions
- **Tool**: A Python function decorated with `@function_tool`
- **Handoff**: Transferring control between specialized agents
- **Runner**: Executes agent conversations
- **Guardrails**: Input/output validation hooks

## Quick Start

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...
python starter.py
```

## Architecture

```
User Input
    │
    ▼
┌─────────────────────┐
│    Triage Agent      │ ──→ Tool calls
│  (routes requests)   │
└──────────┬──────────┘
           │ handoff
    ┌──────┴──────┐
    │             │
    ▼             ▼
┌────────┐  ┌──────────┐
│ Coding │  │ Research │
│ Agent  │  │  Agent   │
└────────┘  └──────────┘
```

## When to Use OpenAI Agents SDK

✅ Simple tool-using agents  
✅ OpenAI-native workflows  
✅ Quick prototyping  
✅ Agent handoffs and routing  
✅ When you want minimal dependencies  
❌ Complex stateful workflows (use LangGraph)  
❌ Multi-framework deployments  

## Resources

- [OpenAI Agents Docs](https://platform.openai.com/docs/agents)
- [Swarm (deprecated predecessor)](https://github.com/openai/swarm)
- [Cookbook](https://cookbook.openai.com/examples/agents)
