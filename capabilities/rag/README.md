# RAG (Retrieval-Augmented Generation)

RAG enhances LLM responses by retrieving relevant context from a knowledge base. This module provides production-ready RAG components including vector store management, document ingestion, chunking strategies, and hybrid retrieval.

## Components

- `vector_store.py` - ChromaDB/FAISS vector store integration
- `chunking_strategies.py` - Multiple document chunking strategies

## Quick Start

```python
from capabilities.rag.vector_store import VectorStoreManager

manager = VectorStoreManager(backend="chroma")
await manager.add_documents(documents)
results = await manager.search("What is RAG?", k=5)
```

## Features

- Multiple backend support (ChromaDB, FAISS, Pgvector)
- Automatic document chunking and embedding
- Hybrid search (dense + sparse)
- Metadata filtering
- Document versioning and updates
