"""
LlamaIndex Starter: RAG Pipeline with Vector Store and Agent

Demonstrates building a production-quality RAG pipeline using LlamaIndex
with document ingestion, vector indexing, a query engine, and an agent
that uses the index as a tool.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

from llama_index.core import (
    Settings,
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.core.agent import ReActAgent
from llama_index.core.llms import LLM
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.tools import QueryEngineTool, ToolMetadata
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def configure_settings() -> None:
    """Configure global LlamaIndex settings."""
    Settings.llm = OpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        temperature=0.1,
        api_key=os.getenv("OPENAI_API_KEY"),
    )
    Settings.embed_model = OpenAIEmbedding(
        model="text-embedding-3-small",
        api_key=os.getenv("OPENAI_API_KEY"),
    )
    Settings.chunk_size = 512
    Settings.chunk_overlap = 50


# ---------------------------------------------------------------------------
# Document creation (sample data)
# ---------------------------------------------------------------------------

SAMPLE_DOCUMENTS = [
    {
        "filename": "agentic_ai_overview.txt",
        "content": """
# Agentic AI Overview

Agentic AI refers to AI systems capable of autonomous goal-directed behavior.
Unlike traditional AI models that respond to single prompts, agentic systems
can plan, take actions, observe results, and iterate toward objectives.

Key characteristics of agentic AI:
1. Autonomy: Can operate without constant human supervision
2. Goal-directedness: Works toward specified objectives
3. Tool use: Can invoke external APIs, databases, and services
4. Memory: Maintains context across interactions
5. Planning: Decomposes complex goals into actionable steps

Leading frameworks include LangGraph, CrewAI, AutoGen, and LlamaIndex.
Each offers different tradeoffs in complexity, performance, and capabilities.

Agentic systems are being deployed in:
- Software development assistance (Devin, GitHub Copilot Workspace)
- Research automation (Elicit, Consensus)
- Customer service (Sierra, Intercom Fin)
- Data analysis (Julius AI, Noteable)
""",
    },
    {
        "filename": "rag_techniques.txt",
        "content": """
# RAG Techniques and Best Practices

Retrieval-Augmented Generation (RAG) enhances LLM responses by retrieving
relevant context from a knowledge base before generating answers.

## Chunking Strategies

Fixed-size chunking: Split documents into equal-sized chunks
- Simple and predictable
- May break semantic units
- Good default: 512 tokens with 50 token overlap

Semantic chunking: Split at natural semantic boundaries
- Preserves meaning better
- More complex to implement
- Best for long-form content

Hierarchical chunking: Create parent/child chunk relationships
- Enables multi-level retrieval
- Good for structured documents

## Embedding Models

OpenAI text-embedding-3-small: Fast, cost-effective, 1536 dimensions
OpenAI text-embedding-3-large: Higher quality, 3072 dimensions
Cohere embed-v3: Good multilingual support
Local models (BGE, E5): No API costs, privacy-preserving

## Retrieval Strategies

Dense retrieval: Pure vector similarity search
Sparse retrieval: BM25/keyword search
Hybrid retrieval: Combine dense + sparse (recommended)
Reranking: Use cross-encoders to rerank results

## Common Issues and Solutions

Low retrieval precision: Use hybrid search + reranking
Missing context: Increase chunk overlap, use parent-child retrieval
Hallucination: Add source citations, use citation-based prompts
Slow queries: Use HNSW indexing, cache frequent queries
""",
    },
    {
        "filename": "vector_databases.txt",
        "content": """
# Vector Databases Comparison

Vector databases store and efficiently search high-dimensional embeddings.

## Key Players in 2025

Pinecone
- Managed cloud service, serverless option
- Excellent performance and scalability
- Best for production workloads
- Pricing: usage-based

Weaviate
- Open source + cloud option
- GraphQL API, multi-modal
- Built-in vectorization
- Good for hybrid search

Qdrant
- Open source + cloud
- Written in Rust (fast)
- Rich filtering capabilities
- Good developer experience

ChromaDB
- Lightweight, embeddable
- Great for development/testing
- SQLite or server mode
- Easiest to get started

Pgvector
- PostgreSQL extension
- No separate infrastructure needed
- ACID compliance
- Best when already using Postgres

FAISS
- Facebook AI Similarity Search
- CPU/GPU optimized
- No persistence built-in
- Best for research/experimentation

## Selection Guide

Development/prototyping: ChromaDB or FAISS
Already on Postgres: pgvector
Need managed service: Pinecone or Weaviate Cloud
Multi-modal data: Weaviate
High throughput production: Qdrant or Pinecone
""",
    },
]


def create_sample_documents(temp_dir: str) -> Path:
    """Create sample text files for indexing."""
    docs_dir = Path(temp_dir) / "docs"
    docs_dir.mkdir(exist_ok=True)

    for doc in SAMPLE_DOCUMENTS:
        (docs_dir / doc["filename"]).write_text(doc["content"])

    return docs_dir


# ---------------------------------------------------------------------------
# Index construction
# ---------------------------------------------------------------------------

def build_index(docs_dir: Path, persist_dir: str | None = None) -> VectorStoreIndex:
    """Build a vector index from documents, with optional persistence."""
    if persist_dir and Path(persist_dir).exists():
        print(f"📂 Loading existing index from {persist_dir}")
        storage_context = StorageContext.from_defaults(persist_dir=persist_dir)
        return load_index_from_storage(storage_context)  # type: ignore[return-value]

    print(f"📄 Loading documents from {docs_dir}")
    documents = SimpleDirectoryReader(str(docs_dir)).load_data()
    print(f"   Loaded {len(documents)} documents")

    # Use sentence splitter for better chunking
    splitter = SentenceSplitter(chunk_size=512, chunk_overlap=50)
    nodes = splitter.get_nodes_from_documents(documents)
    print(f"   Created {len(nodes)} nodes")

    print("🔢 Building vector index...")
    index = VectorStoreIndex(nodes, show_progress=True)

    if persist_dir:
        index.storage_context.persist(persist_dir=persist_dir)
        print(f"💾 Index saved to {persist_dir}")

    return index


# ---------------------------------------------------------------------------
# Query engine setup
# ---------------------------------------------------------------------------

def create_query_engine(index: VectorStoreIndex) -> Any:
    """Create a query engine with source citation."""
    return index.as_query_engine(
        similarity_top_k=3,
        response_mode="tree_summarize",
        verbose=True,
    )


def create_retriever(index: VectorStoreIndex) -> Any:
    """Create a retriever for direct node retrieval."""
    return index.as_retriever(similarity_top_k=5)


# ---------------------------------------------------------------------------
# Agent setup
# ---------------------------------------------------------------------------

def create_rag_agent(index: VectorStoreIndex) -> ReActAgent:
    """Create a ReAct agent that uses the RAG index as a tool."""
    query_engine = create_query_engine(index)

    tools = [
        QueryEngineTool(
            query_engine=query_engine,
            metadata=ToolMetadata(
                name="knowledge_base",
                description=(
                    "Useful for answering questions about agentic AI, RAG techniques, "
                    "and vector databases. Use this tool when you need factual information "
                    "from the knowledge base."
                ),
            ),
        )
    ]

    llm: LLM = OpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        temperature=0.0,
    )

    agent = ReActAgent.from_tools(
        tools,
        llm=llm,
        verbose=True,
        max_iterations=5,
    )

    return agent


# ---------------------------------------------------------------------------
# Demo queries
# ---------------------------------------------------------------------------

DEMO_QUERIES = [
    "What are the main characteristics of agentic AI systems?",
    "Compare the different chunking strategies for RAG pipelines.",
    "Which vector database should I use for a production workload?",
    "What is hybrid retrieval and when should I use it?",
]


def run_rag_demo() -> None:
    """Run the full RAG pipeline demo."""
    configure_settings()

    with tempfile.TemporaryDirectory() as temp_dir:
        # Create sample documents
        docs_dir = create_sample_documents(temp_dir)

        # Build index
        index = build_index(docs_dir)

        # Demonstrate direct query engine
        print("\n" + "=" * 60)
        print("📚 DIRECT QUERY ENGINE DEMO")
        print("=" * 60)

        query_engine = create_query_engine(index)
        question = DEMO_QUERIES[0]
        print(f"\nQ: {question}")
        response = query_engine.query(question)
        print(f"\nA: {response.response}")
        print(f"\n📎 Sources:")
        for node in response.source_nodes:
            print(f"   - {node.node.metadata.get('file_name', 'unknown')} "
                  f"(score: {node.score:.3f})")

        # Demonstrate agent
        print("\n" + "=" * 60)
        print("🤖 RAG AGENT DEMO")
        print("=" * 60)

        agent = create_rag_agent(index)
        complex_question = (
            "I'm building a RAG application and need to choose between ChromaDB "
            "and pgvector. What are the tradeoffs? Also, what embedding model "
            "would you recommend?"
        )
        print(f"\nQ: {complex_question}")
        response = agent.chat(complex_question)
        print(f"\nA: {response.response}")


if __name__ == "__main__":
    run_rag_demo()
