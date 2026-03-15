# Research Agent

A LangGraph-based autonomous research agent that searches the web, retrieves documents, and synthesizes findings into a structured report.

## Features

- 🔍 Multi-step web research with tool use
- 📄 Structured report generation (Markdown)
- 🔄 Iterative search refinement
- 📡 Streaming output
- 🛡️ Graceful error handling and retries

## Quick Start

```bash
export OPENAI_API_KEY=sk-...
python agent.py "Latest advances in multimodal AI 2025"
```

## Architecture

```
START
  │
  ▼
Agent (GPT-4o with tools)
  │
  ├─── [has tool calls] ──▶ Tools (web_search, get_webpage)
  │                               │
  │                               └──▶ Agent (loop)
  │
  └─── [done researching] ──▶ Finalize Report
                                       │
                                      END
```

## Tools

| Tool | Description |
|------|-------------|
| `search_web` | Searches the web for information |
| `get_webpage` | Fetches and reads webpage content |

## Customization

Replace the simulated tools with real implementations:

```python
# Use Tavily for real web search
from langchain_community.tools.tavily_search import TavilySearchResults

search_tool = TavilySearchResults(max_results=5)
```

## Output Format

The agent produces a Markdown report with:
1. **Executive Summary**
2. **Key Findings**
3. **Supporting Evidence**
4. **Conclusions**
5. **Sources**
