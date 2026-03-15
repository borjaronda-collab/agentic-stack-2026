# RAG Agent

A LlamaIndex-powered Retrieval-Augmented Generation (RAG) agent that builds a vector index from documents and answers questions with source citations.

## Features

- 📄 Document ingestion from any directory
- 🔍 Semantic similarity search with score thresholding
- 💬 Multi-turn conversation with context
- 📖 Source citations for every answer
- 💾 Index persistence (no re-indexing on restart)

## Quick Start

```bash
export OPENAI_API_KEY=sk-...
pip install llama-index llama-index-llms-openai llama-index-embeddings-openai
python rag_agent.py
```

## Using with Your Own Documents

```python
from examples.rag_agent.rag_agent import setup_llm, build_index, RAGAgent

setup_llm()
index = build_index("path/to/your/docs", persist_dir=".index")
agent = RAGAgent(index, top_k=5)

# Single question
result = agent.query("What is the main topic of these documents?")
print(result["answer"])

# Multi-turn chat
agent.chat("Tell me about the key themes")
agent.chat("Can you elaborate on the second theme?")
```

## Architecture

```
Documents → Chunker → Embedder → ChromaDB
                                     │
Query ─────────────────▶ Embedder ──▶ Similarity Search
                                     │
                               Top-K Chunks
                                     │
                               LLM (GPT-4o)
                                     │
                           Answer + Citations
```
