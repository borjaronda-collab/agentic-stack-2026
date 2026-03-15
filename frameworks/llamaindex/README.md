# LlamaIndex

LlamaIndex (formerly GPT Index) is a data framework for building LLM applications over custom data. It excels at RAG (Retrieval-Augmented Generation), data ingestion, and building knowledge-grounded agents.

## Key Concepts

- **Documents & Nodes**: Data ingestion and chunking primitives
- **VectorStoreIndex**: Primary index type for semantic search
- **QueryEngine**: Interface for natural language queries over indexed data
- **Retriever**: Component that fetches relevant context
- **AgentRunner**: Orchestrates tool-using agents over indexes

## Quick Start

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...
python starter.py
```

## RAG Pipeline Architecture

```
Documents → Chunking → Embeddings → VectorStore
                                          │
User Query → Embedding → Similarity ──────┤
                          Search          │
                                   Retrieved Context
                                          │
                                   LLM + Prompt → Answer
```

## When to Use LlamaIndex

✅ Building Q&A systems over private documents  
✅ RAG pipelines with document retrieval  
✅ Multi-document synthesis  
✅ Structured data querying  
✅ Knowledge base construction  
❌ Pure conversational agents (use AutoGen/CrewAI)  
❌ Complex workflow orchestration (use LangGraph)  

## Resources

- [Official Docs](https://docs.llamaindex.ai)
- [LlamaHub](https://llamahub.ai) - Data loaders and tools
- [LlamaCloud](https://cloud.llamaindex.ai) - Managed pipelines
