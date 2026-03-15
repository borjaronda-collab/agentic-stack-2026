"""
RAG Agent — LlamaIndex-powered retrieval-augmented generation agent.

Ingests documents, builds a vector index, and answers questions
with cited sources from the knowledge base.
"""
from __future__ import annotations

import asyncio
import logging
import os
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)

try:
    from llama_index.core import (
        Settings,
        SimpleDirectoryReader,
        StorageContext,
        VectorStoreIndex,
        load_index_from_storage,
    )
    from llama_index.core.chat_engine import CondensePlusContextChatEngine
    from llama_index.core.memory import ChatMemoryBuffer
    from llama_index.core.node_parser import SentenceSplitter
    from llama_index.core.postprocessor import SimilarityPostprocessor
    from llama_index.core.response_synthesizers import get_response_synthesizer
    from llama_index.embeddings.openai import OpenAIEmbedding
    from llama_index.llms.openai import OpenAI
    _LLAMA_AVAILABLE = True
except ImportError:
    _LLAMA_AVAILABLE = False
    logger.warning("LlamaIndex not installed. Run: pip install llama-index llama-index-llms-openai")


SAMPLE_DOCUMENTS = [
    {
        "filename": "ai_agents_overview.txt",
        "content": """
AI Agents in 2025: A Comprehensive Overview

AI agents are autonomous software systems that perceive their environment,
make decisions, and take actions to achieve goals. Modern AI agents combine
several key capabilities:

1. Language Understanding: Using large language models (LLMs) to understand
   natural language instructions and generate responses.

2. Tool Use: Calling external APIs, searching the web, running code, or
   querying databases to gather information or take actions.

3. Memory Systems: Maintaining context across conversations using both
   short-term working memory and long-term vector-based memory.

4. Planning: Breaking complex tasks into sub-tasks and reasoning about
   the best sequence of actions.

Key frameworks in 2025 include LangGraph (stateful graph-based agents),
CrewAI (role-based multi-agent systems), LlamaIndex (RAG-first agents),
and AutoGen (conversational multi-agent systems).
        """,
    },
    {
        "filename": "rag_explained.txt",
        "content": """
Retrieval-Augmented Generation (RAG): Technical Deep Dive

RAG is a technique that enhances LLM responses by retrieving relevant
documents from a knowledge base before generating an answer.

Architecture:
1. Ingestion: Documents are chunked, embedded, and stored in a vector database
2. Retrieval: Query is embedded and used to find similar document chunks
3. Augmentation: Retrieved chunks are added to the LLM prompt as context
4. Generation: LLM generates response grounded in retrieved information

Advanced RAG techniques:
- Hybrid search: Combine dense (vector) and sparse (BM25) retrieval
- Reranking: Use a cross-encoder to rerank retrieved results
- Query expansion: Generate multiple query variants for better recall
- Recursive retrieval: Follow references to retrieve related documents

Common vector databases: ChromaDB, FAISS, Pinecone, Weaviate, Qdrant
        """,
    },
    {
        "filename": "production_deployment.txt",
        "content": """
Deploying AI Agents to Production

Production AI agent deployments require careful attention to:

1. Reliability
   - Retry logic with exponential backoff
   - Circuit breakers for external services
   - Fallback models (e.g., gpt-4o-mini when gpt-4o is unavailable)
   - Timeout handling

2. Observability
   - Structured logging with correlation IDs
   - Distributed tracing (OpenTelemetry)
   - Prometheus metrics (latency, token usage, error rates)
   - Grafana dashboards

3. Cost Management
   - Token counting per request
   - Budget alerts
   - Caching for repeated queries
   - Model selection based on task complexity

4. Security
   - API key rotation
   - Input sanitization
   - Output filtering
   - Rate limiting per user

5. Scaling
   - Horizontal scaling with Kubernetes
   - Connection pooling
   - Async execution
   - Queue-based task processing
        """,
    },
]


if _LLAMA_AVAILABLE:
    def setup_llm(model: str = "gpt-4o") -> None:
        """Configure LlamaIndex global settings."""
        Settings.llm = OpenAI(model=model, temperature=0)
        Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small")
        Settings.node_parser = SentenceSplitter(chunk_size=512, chunk_overlap=50)

    def create_sample_docs(directory: str) -> None:
        """Write sample documents to a temporary directory."""
        for doc in SAMPLE_DOCUMENTS:
            path = Path(directory) / doc["filename"]
            path.write_text(doc["content"].strip())

    def build_index(docs_dir: str, persist_dir: str | None = None) -> VectorStoreIndex:
        """Build a VectorStoreIndex from documents in a directory."""
        reader = SimpleDirectoryReader(docs_dir)
        documents = reader.load_data()
        logger.info("Loaded %d documents", len(documents))

        index = VectorStoreIndex.from_documents(documents, show_progress=True)

        if persist_dir:
            index.storage_context.persist(persist_dir=persist_dir)
            logger.info("Index persisted to %s", persist_dir)

        return index

    def load_or_build_index(docs_dir: str, persist_dir: str) -> VectorStoreIndex:
        """Load an existing index or build a new one."""
        if Path(persist_dir).exists() and any(Path(persist_dir).iterdir()):
            logger.info("Loading existing index from %s", persist_dir)
            storage_context = StorageContext.from_defaults(persist_dir=persist_dir)
            return load_index_from_storage(storage_context)
        return build_index(docs_dir, persist_dir)

    class RAGAgent:
        """
        RAG agent that answers questions using a vector index.
        Supports both single-turn and multi-turn conversation.
        """

        def __init__(self, index: VectorStoreIndex, top_k: int = 3) -> None:
            self._index = index
            self._top_k = top_k
            self._query_engine = index.as_query_engine(
                similarity_top_k=top_k,
                response_synthesizer=get_response_synthesizer(response_mode="compact"),
                node_postprocessors=[SimilarityPostprocessor(similarity_cutoff=0.7)],
            )
            self._chat_engine = CondensePlusContextChatEngine.from_defaults(
                retriever=index.as_retriever(similarity_top_k=top_k),
                memory=ChatMemoryBuffer.from_defaults(token_limit=4000),
                verbose=False,
            )

        def query(self, question: str) -> dict:
            """Answer a single question with source citations."""
            response = self._query_engine.query(question)
            sources = []
            for node in response.source_nodes:
                sources.append({
                    "file": node.metadata.get("file_name", "unknown"),
                    "score": round(node.score or 0, 3),
                    "text": node.text[:200] + "...",
                })
            return {
                "answer": str(response),
                "sources": sources,
            }

        def chat(self, message: str) -> str:
            """Chat with conversation history."""
            response = self._chat_engine.chat(message)
            return str(response)

        def reset_conversation(self) -> None:
            """Clear conversation history."""
            self._chat_engine.reset()

    async def run_rag_agent() -> None:
        """Demo: build an index and answer questions."""
        setup_llm()

        with tempfile.TemporaryDirectory() as docs_dir:
            with tempfile.TemporaryDirectory() as persist_dir:
                print("📚 Creating sample documents...")
                create_sample_docs(docs_dir)

                print("🔨 Building vector index...")
                index = build_index(docs_dir, persist_dir)
                agent = RAGAgent(index, top_k=3)

                questions = [
                    "What are the key capabilities of AI agents?",
                    "How does RAG work?",
                    "What are the main considerations for deploying AI agents to production?",
                ]

                print("\n" + "=" * 60)
                for question in questions:
                    print(f"\n❓ {question}")
                    result = agent.query(question)
                    print(f"💬 {result['answer']}")
                    if result["sources"]:
                        print("📖 Sources:")
                        for src in result["sources"]:
                            print(f"   - {src['file']} (score: {src['score']})")
                    print()

else:
    async def run_rag_agent() -> None:
        print("ERROR: LlamaIndex not installed.")
        print("Install with: pip install llama-index llama-index-llms-openai llama-index-embeddings-openai")


if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        print("⚠️  OPENAI_API_KEY not set.")
        import sys
        sys.exit(1)
    asyncio.run(run_rag_agent())
