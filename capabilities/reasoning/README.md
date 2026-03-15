# Reasoning

This module provides pluggable reasoning engines implementing Chain-of-Thought (CoT), ReAct, and Tree-of-Thought (ToT) planning strategies for agent decision-making.

## Components

- `reasoning_engine.py` - CoT, ReAct, and ToT reasoning implementations

## Strategies

| Strategy | Best For | Overhead |
|----------|----------|----------|
| CoT | Complex reasoning tasks | Low |
| ReAct | Tool-using agents | Medium |
| ToT | Exploratory problem solving | High |

## Quick Start

```python
from capabilities.reasoning.reasoning_engine import get_reasoning_engine

engine = get_reasoning_engine("react")
result = await engine.reason(query="What is 2+2?", tools=[calculator])
```
