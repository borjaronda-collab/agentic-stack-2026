# Examples

Complete, runnable end-to-end agent examples demonstrating common patterns.

## Examples

| Example | Description | Key Patterns |
|---------|-------------|-------------|
| [Research Agent](research_agent/) | Web research with summarization | Tool use, multi-step planning |
| [Multi-Agent Workflow](multi_agent_workflow/) | Orchestrated agent team | Coordination, handoffs |
| [RAG Agent](rag_agent/) | Document Q&A with RAG | Vector search, context injection |
| [Tool-Using Agent](tool_using_agent/) | Agent with multiple tools | Tool registry, function calling |
| [Conversation Agent](conversation_agent/) | Stateful conversations | Memory, dialog management |

## Running Examples

```bash
# Set your API key
export OPENAI_API_KEY=sk-...

# Run any example
python examples/research_agent/agent.py
python examples/rag_agent/rag_agent.py
```
