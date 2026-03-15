# Agno

Agno (formerly Phidata) is a high-performance framework for building typed, multimodal AI agents. It emphasizes speed, type safety, and a clean developer experience with built-in support for memory, knowledge, and tools.

## Key Concepts

- **Agent**: Typed agent with model, tools, knowledge, and memory
- **Model**: Pluggable LLM backends (OpenAI, Anthropic, Groq, etc.)
- **Tools**: Typed tool functions with automatic schema generation
- **Knowledge**: Built-in RAG with vector stores
- **Memory**: Persistent conversation and session memory
- **Team**: Multi-agent coordination

## Quick Start

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...
python starter.py
```

## Performance

Agno is benchmarked as one of the fastest agent frameworks:
```
Framework      | Init Time | Response Time
---------------|-----------|---------------
Agno           | ~2ms      | ~100ms
LangGraph      | ~50ms     | ~150ms
CrewAI         | ~100ms    | ~200ms
```

## When to Use Agno

✅ Performance-critical applications  
✅ Multimodal agents (text + images + audio)  
✅ Clean, typed agent definitions  
✅ Rapid prototyping with production path  
✅ Multi-agent teams with clear specialization  

## Resources

- [Official Docs](https://docs.agno.com)
- [GitHub](https://github.com/agno-agi/agno)
- [Cookbook](https://docs.agno.com/examples)
