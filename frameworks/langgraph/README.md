# LangGraph

LangGraph is a library for building stateful, multi-actor applications with LLMs, built on top of LangChain. It models agent workflows as directed graphs where nodes are computation steps and edges define flow control.

## Key Concepts

- **StateGraph**: The core graph structure with typed state
- **Nodes**: Functions that read/write to the shared state
- **Edges**: Conditional or unconditional transitions between nodes
- **Checkpointing**: Built-in state persistence for long-running workflows
- **Human-in-the-Loop**: First-class support for interrupting and resuming

## Quick Start

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...
python starter.py
```

## Example Output

```
🔍 Research Agent Starting...
Task: Research the latest developments in quantum computing
[researcher] Searching for: quantum computing 2024 breakthroughs
[analyst]   Analyzing 5 sources...
[writer]    Drafting summary...

📝 Final Report:
Quantum computing in 2024 saw significant advances in...
```

## Architecture

```
START
  │
  ▼
┌─────────┐    ┌──────────┐    ┌────────┐
│ Planner │───▶│Researcher│───▶│Analyst │
└─────────┘    └──────────┘    └────┬───┘
                    ▲               │
                    │   more_data   │
                    └───────────────┘
                                    │ done
                                    ▼
                               ┌────────┐
                               │ Writer │
                               └────┬───┘
                                    │
                                    ▼
                                   END
```

## When to Use LangGraph

✅ Complex multi-step workflows with branching  
✅ Human-in-the-loop approval flows  
✅ Long-running agents requiring state persistence  
✅ Workflows needing retry/error recovery logic  
❌ Simple single-turn Q&A  
❌ Purely RAG-based applications (use LlamaIndex instead)  

## Resources

- [Official Docs](https://langchain-ai.github.io/langgraph/)
- [LangGraph Studio](https://github.com/langchain-ai/langgraph-studio)
- [Templates](https://github.com/langchain-ai/langgraph/tree/main/examples)
