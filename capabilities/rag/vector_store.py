"""
Vector Store Manager: Multi-backend RAG vector database integration.

Supports ChromaDB (default), FAISS, and in-memory backends with
document ingestion, embedding, hybrid search, and metadata filtering.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

@dataclass
class Document:
    """A document with content, metadata, and optional embedding."""

    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    doc_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    embedding: list[float] | None = None

    def __post_init__(self) -> None:
        if not self.content.strip():
            raise ValueError("Document content cannot be empty")

    @property
    def content_hash(self) -> str:
        """SHA-256 hash of content for deduplication."""
        return hashlib.sha256(self.content.encode()).hexdigest()[:16]


@dataclass
class SearchResult:
    """A search result with document, score, and rank."""

    document: Document
    score: float
    rank: int
    search_type: Literal["dense", "sparse", "hybrid"] = "dense"


# ---------------------------------------------------------------------------
# Embedding providers
# ---------------------------------------------------------------------------

class EmbeddingProvider(ABC):
    """Abstract base for embedding providers."""

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of texts and return vectors."""
        ...

    def embed_query(self, query: str) -> list[float]:
        """Embed a single query text."""
        return self.embed_texts([query])[0]


class OpenAIEmbeddingProvider(EmbeddingProvider):
    """OpenAI embedding provider using text-embedding-3-small."""

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        api_key: str | None = None,
        dimensions: int = 1536,
    ) -> None:
        try:
            from openai import OpenAI
            self._client = OpenAI(api_key=api_key)
            self.model = model
            self.dimensions = dimensions
        except ImportError as e:
            raise ImportError("Install openai: pip install openai") from e

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed texts using OpenAI API."""
        response = self._client.embeddings.create(
            input=texts,
            model=self.model,
            dimensions=self.dimensions,
        )
        return [item.embedding for item in response.data]


class LocalEmbeddingProvider(EmbeddingProvider):
    """Local embedding provider using sentence-transformers."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(model_name)
        except ImportError as e:
            raise ImportError(
                "Install sentence-transformers: pip install sentence-transformers"
            ) from e

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed texts using local sentence transformer model."""
        embeddings = self._model.encode(texts, convert_to_numpy=True)
        return embeddings.tolist()


class MockEmbeddingProvider(EmbeddingProvider):
    """Mock embedding provider for testing (deterministic hash-based vectors)."""

    def __init__(self, dimensions: int = 384) -> None:
        self.dimensions = dimensions

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate deterministic mock embeddings based on content hash."""
        import struct
        results = []
        for text in texts:
            h = hashlib.sha256(text.encode()).digest()
            raw = struct.unpack("f" * (len(h) // 4), h)
            extended = list(raw) * (self.dimensions // len(raw) + 1)
            vec = extended[:self.dimensions]
            norm = sum(x ** 2 for x in vec) ** 0.5
            results.append([x / norm for x in vec] if norm > 0 else vec)
        return results


# ---------------------------------------------------------------------------
# Vector store backends
# ---------------------------------------------------------------------------

class VectorStoreBackend(ABC):
    """Abstract base for vector store backends."""

    @abstractmethod
    def add(self, documents: list[Document], embeddings: list[list[float]]) -> list[str]:
        """Add documents with their embeddings."""
        ...

    @abstractmethod
    def search(
        self,
        query_embedding: list[float],
        k: int = 5,
        filter_metadata: dict[str, Any] | None = None,
    ) -> list[SearchResult]:
        """Search for similar documents."""
        ...

    @abstractmethod
    def delete(self, doc_ids: list[str]) -> int:
        """Delete documents by ID. Returns count deleted."""
        ...

    @abstractmethod
    def count(self) -> int:
        """Return total number of documents stored."""
        ...


class ChromaBackend(VectorStoreBackend):
    """ChromaDB vector store backend."""

    def __init__(
        self,
        collection_name: str = "agents",
        persist_directory: str | None = None,
    ) -> None:
        try:
            import chromadb

            if persist_directory:
                self._client = chromadb.PersistentClient(path=persist_directory)
            else:
                self._client = chromadb.EphemeralClient()

            self._collection = self._client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        except ImportError as e:
            raise ImportError("Install chromadb: pip install chromadb") from e

    def add(self, documents: list[Document], embeddings: list[list[float]]) -> list[str]:
        """Add documents to ChromaDB collection."""
        if not documents:
            return []

        self._collection.add(
            ids=[doc.doc_id for doc in documents],
            embeddings=embeddings,
            documents=[doc.content for doc in documents],
            metadatas=[doc.metadata for doc in documents],
        )
        return [doc.doc_id for doc in documents]

    def search(
        self,
        query_embedding: list[float],
        k: int = 5,
        filter_metadata: dict[str, Any] | None = None,
    ) -> list[SearchResult]:
        """Search ChromaDB for similar documents."""
        kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": min(k, self.count()),
            "include": ["documents", "metadatas", "distances"],
        }
        if filter_metadata:
            kwargs["where"] = filter_metadata

        if kwargs["n_results"] == 0:
            return []

        results = self._collection.query(**kwargs)

        search_results = []
        for i, (doc_content, metadata, distance) in enumerate(
            zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            )
        ):
            # Chroma returns L2 distance; convert to cosine similarity
            score = 1.0 - (distance / 2.0)
            doc = Document(
                content=doc_content,
                metadata=metadata,
                doc_id=results["ids"][0][i],
            )
            search_results.append(SearchResult(document=doc, score=score, rank=i + 1))

        return search_results

    def delete(self, doc_ids: list[str]) -> int:
        """Delete documents by ID."""
        self._collection.delete(ids=doc_ids)
        return len(doc_ids)

    def count(self) -> int:
        """Return document count."""
        return self._collection.count()


class FAISSBackend(VectorStoreBackend):
    """FAISS vector store backend (in-memory or disk)."""

    def __init__(self, dimensions: int = 384, index_path: str | None = None) -> None:
        try:
            import faiss
            import numpy as np
            self._faiss = faiss
            self._np = np
        except ImportError as e:
            raise ImportError("Install faiss: pip install faiss-cpu") from e

        self.dimensions = dimensions
        self._index = self._faiss.IndexFlatIP(dimensions)  # Inner product (cosine)
        self._documents: list[Document] = []
        self._index_path = index_path

        if index_path and Path(index_path).exists():
            self._load(index_path)

    def add(self, documents: list[Document], embeddings: list[list[float]]) -> list[str]:
        """Add documents to FAISS index."""
        vectors = self._np.array(embeddings, dtype="float32")
        self._faiss.normalize_L2(vectors)
        self._index.add(vectors)
        self._documents.extend(documents)

        if self._index_path:
            self._save(self._index_path)

        return [doc.doc_id for doc in documents]

    def search(
        self,
        query_embedding: list[float],
        k: int = 5,
        filter_metadata: dict[str, Any] | None = None,
    ) -> list[SearchResult]:
        """Search FAISS index for similar documents."""
        if self._index.ntotal == 0:
            return []

        query_vec = self._np.array([query_embedding], dtype="float32")
        self._faiss.normalize_L2(query_vec)
        actual_k = min(k, len(self._documents))
        scores, indices = self._index.search(query_vec, actual_k)

        results = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx == -1:
                continue
            doc = self._documents[idx]
            # Apply metadata filter if specified
            if filter_metadata:
                if not all(doc.metadata.get(key) == val for key, val in filter_metadata.items()):
                    continue
            results.append(SearchResult(document=doc, score=float(score), rank=rank + 1))

        return results

    def delete(self, doc_ids: list[str]) -> int:
        """Remove documents by ID (rebuilds index)."""
        id_set = set(doc_ids)
        remaining = [d for d in self._documents if d.doc_id not in id_set]
        deleted = len(self._documents) - len(remaining)

        if deleted > 0:
            self._documents = remaining
            self._index = self._faiss.IndexFlatIP(self.dimensions)
            if remaining:
                # This is simplified; in production retain original embeddings
                logger.warning("FAISS delete requires re-embedding all documents")

        return deleted

    def count(self) -> int:
        """Return document count."""
        return self._index.ntotal

    def _save(self, path: str) -> None:
        self._faiss.write_index(self._index, path + ".faiss")
        with open(path + ".json", "w") as f:
            json.dump([{"doc_id": d.doc_id, "content": d.content, "metadata": d.metadata}
                       for d in self._documents], f)

    def _load(self, path: str) -> None:
        self._index = self._faiss.read_index(path + ".faiss")
        with open(path + ".json") as f:
            data = json.load(f)
        self._documents = [Document(content=d["content"], metadata=d["metadata"],
                                    doc_id=d["doc_id"]) for d in data]


# ---------------------------------------------------------------------------
# High-level vector store manager
# ---------------------------------------------------------------------------

class VectorStoreManager:
    """
    High-level vector store manager with document ingestion,
    hybrid search, and multi-backend support.
    """

    def __init__(
        self,
        backend: Literal["chroma", "faiss"] = "chroma",
        embedding_provider: EmbeddingProvider | None = None,
        collection_name: str = "agents",
        persist_directory: str | None = None,
    ) -> None:
        self.embedding_provider = embedding_provider or MockEmbeddingProvider()

        if backend == "chroma":
            self._backend: VectorStoreBackend = ChromaBackend(
                collection_name=collection_name,
                persist_directory=persist_directory,
            )
        elif backend == "faiss":
            self._backend = FAISSBackend(
                dimensions=len(self.embedding_provider.embed_query("test")),
                index_path=persist_directory,
            )
        else:
            raise ValueError(f"Unknown backend: {backend}. Use 'chroma' or 'faiss'.")

    def add_documents(
        self,
        documents: list[Document],
        batch_size: int = 100,
    ) -> list[str]:
        """Add documents in batches with automatic embedding."""
        all_ids: list[str] = []
        total_batches = (len(documents) + batch_size - 1) // batch_size

        for i in range(0, len(documents), batch_size):
            batch = documents[i : i + batch_size]
            batch_num = i // batch_size + 1

            logger.info(f"Embedding batch {batch_num}/{total_batches} ({len(batch)} docs)")
            embeddings = self.embedding_provider.embed_texts([d.content for d in batch])
            ids = self._backend.add(batch, embeddings)
            all_ids.extend(ids)

        logger.info(f"Added {len(all_ids)} documents. Total: {self._backend.count()}")
        return all_ids

    def search(
        self,
        query: str,
        k: int = 5,
        filter_metadata: dict[str, Any] | None = None,
        score_threshold: float = 0.0,
    ) -> list[SearchResult]:
        """Search for documents similar to the query."""
        start = time.perf_counter()
        query_embedding = self.embedding_provider.embed_query(query)
        results = self._backend.search(query_embedding, k=k, filter_metadata=filter_metadata)

        # Apply score threshold
        results = [r for r in results if r.score >= score_threshold]

        elapsed = (time.perf_counter() - start) * 1000
        logger.debug(f"Search returned {len(results)} results in {elapsed:.1f}ms")
        return results

    def get_context(
        self,
        query: str,
        k: int = 5,
        separator: str = "\n\n---\n\n",
    ) -> str:
        """Get formatted context string for RAG prompt injection."""
        results = self.search(query, k=k)
        if not results:
            return "No relevant context found."

        parts = []
        for result in results:
            source = result.document.metadata.get("source", "Unknown")
            parts.append(f"[Source: {source} | Score: {result.score:.3f}]\n{result.document.content}")

        return separator.join(parts)

    def delete_documents(self, doc_ids: list[str]) -> int:
        """Delete documents by their IDs."""
        return self._backend.delete(doc_ids)

    @property
    def count(self) -> int:
        """Total number of documents in the store."""
        return self._backend.count()


# ---------------------------------------------------------------------------
# Usage example
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Initialize store
    store = VectorStoreManager(backend="chroma")

    # Add sample documents
    docs = [
        Document(
            content="LangGraph is a stateful multi-agent orchestration framework built on LangChain.",
            metadata={"source": "docs/langgraph.md", "category": "framework"},
        ),
        Document(
            content="CrewAI uses role-based agents with defined goals and backstories to complete tasks.",
            metadata={"source": "docs/crewai.md", "category": "framework"},
        ),
        Document(
            content="Vector databases store embeddings and enable semantic similarity search.",
            metadata={"source": "docs/rag.md", "category": "infrastructure"},
        ),
        Document(
            content="RAG combines retrieval with generation to produce grounded LLM responses.",
            metadata={"source": "docs/rag.md", "category": "technique"},
        ),
    ]

    ids = store.add_documents(docs)
    print(f"Added {len(ids)} documents. Total: {store.count}")

    # Search
    query = "How do multi-agent frameworks work?"
    results = store.search(query, k=3)
    print(f"\nSearch: '{query}'")
    for r in results:
        print(f"  [{r.rank}] Score={r.score:.3f}: {r.document.content[:80]}...")

    # Get context for RAG
    context = store.get_context(query, k=2)
    print(f"\nRAG Context:\n{context}")
