# Multi-Agent Workflow

A CrewAI-based multi-agent pipeline that chains three specialized agents to produce publication-ready content: Researcher → Analyst → Writer.

## Workflow

```
Topic Input
    │
    ▼
┌──────────────────┐
│ Research Analyst │  Gathers facts, trends, data points
└────────┬─────────┘
         │ research brief
         ▼
┌──────────────────┐
│ Strategic Analyst│  Identifies insights, compares approaches
└────────┬─────────┘
         │ strategic analysis
         ▼
┌──────────────────┐
│ Content Director │  Writes publication-ready article
└────────┬─────────┘
         │
         ▼
    Final Article (Markdown)
```

## Quick Start

```bash
export OPENAI_API_KEY=sk-...
python orchestrator.py "The future of AI coding assistants"
```

## Agents

| Agent | Role | Specialization |
|-------|------|---------------|
| Researcher | Senior Research Analyst | Finding and verifying facts |
| Analyst | Strategic Analyst | Insight extraction and synthesis |
| Writer | Content Director | Clear, engaging writing |

## Customization

Add more agents or change the process type:

```python
from crewai import Process

# Hierarchical process with manager agent
crew = Crew(
    agents=[...],
    tasks=[...],
    process=Process.hierarchical,
    manager_llm=ChatOpenAI(model="gpt-4o"),
)
```
