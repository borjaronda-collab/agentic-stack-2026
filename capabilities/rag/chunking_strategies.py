"""
Chunking Strategies: Multiple document chunking approaches for RAG pipelines.

Implements fixed-size, semantic, recursive, and sentence-based chunking
with configurable overlap and metadata preservation.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Chunk:
    """A text chunk with metadata and position information."""

    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    chunk_index: int = 0
    start_char: int = 0
    end_char: int = 0
    chunk_strategy: str = "unknown"

    @property
    def token_estimate(self) -> int:
        """Rough token count estimate (words * 1.3)."""
        return int(len(self.content.split()) * 1.3)


class ChunkingStrategy(ABC):
    """Abstract base class for chunking strategies."""

    @abstractmethod
    def chunk(self, text: str, metadata: dict[str, Any] | None = None) -> list[Chunk]:
        """Split text into chunks."""
        ...

    def _make_chunk(
        self,
        content: str,
        index: int,
        start: int,
        end: int,
        metadata: dict[str, Any],
        strategy: str,
    ) -> Chunk:
        """Create a chunk with metadata."""
        chunk_meta = {**metadata, "chunk_index": index, "strategy": strategy}
        return Chunk(
            content=content.strip(),
            metadata=chunk_meta,
            chunk_index=index,
            start_char=start,
            end_char=end,
            chunk_strategy=strategy,
        )


class FixedSizeChunker(ChunkingStrategy):
    """
    Fixed-size chunking by character count with configurable overlap.

    Best for: Simple, predictable chunking when semantic boundaries don't matter.
    Tradeoffs: May cut mid-sentence; consistent chunk sizes.
    """

    def __init__(self, chunk_size: int = 1000, overlap: int = 100) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if overlap < 0 or overlap >= chunk_size:
            raise ValueError("overlap must be >= 0 and < chunk_size")
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, text: str, metadata: dict[str, Any] | None = None) -> list[Chunk]:
        """Split text into fixed-size character chunks with overlap."""
        meta = metadata or {}
        chunks = []
        step = self.chunk_size - self.overlap
        idx = 0

        for start in range(0, len(text), step):
            end = min(start + self.chunk_size, len(text))
            content = text[start:end]
            if content.strip():
                chunks.append(self._make_chunk(content, idx, start, end, meta, "fixed_size"))
                idx += 1
            if end == len(text):
                break

        return chunks


class SentenceChunker(ChunkingStrategy):
    """
    Sentence-based chunking that groups sentences into chunks.

    Best for: Preserving sentence integrity; good general-purpose choice.
    Tradeoffs: Variable chunk sizes; requires sentence detection.
    """

    def __init__(
        self,
        sentences_per_chunk: int = 5,
        sentence_overlap: int = 1,
    ) -> None:
        if sentences_per_chunk <= 0:
            raise ValueError("sentences_per_chunk must be positive")
        self.sentences_per_chunk = sentences_per_chunk
        self.sentence_overlap = max(0, min(sentence_overlap, sentences_per_chunk - 1))
        self._sentence_pattern = re.compile(r"(?<=[.!?])\s+")

    def _split_sentences(self, text: str) -> list[str]:
        """Split text into sentences using regex."""
        sentences = self._sentence_pattern.split(text)
        return [s.strip() for s in sentences if s.strip()]

    def chunk(self, text: str, metadata: dict[str, Any] | None = None) -> list[Chunk]:
        """Split text into sentence-grouped chunks."""
        meta = metadata or {}
        sentences = self._split_sentences(text)

        if not sentences:
            return []

        chunks = []
        step = self.sentences_per_chunk - self.sentence_overlap
        idx = 0
        char_pos = 0

        for start in range(0, len(sentences), step):
            end = min(start + self.sentences_per_chunk, len(sentences))
            group = sentences[start:end]
            content = " ".join(group)
            chunk_start = text.find(group[0], char_pos)
            chunk_end = chunk_start + len(content)

            if content.strip():
                chunks.append(self._make_chunk(content, idx, chunk_start, chunk_end, meta, "sentence"))
                idx += 1

            char_pos = max(0, chunk_start)
            if end == len(sentences):
                break

        return chunks


class RecursiveChunker(ChunkingStrategy):
    """
    Recursive character text splitter that preserves semantic structure.

    Splits on progressively smaller separators (paragraphs → sentences → words).
    Best for: Most document types; preserves natural text structure.
    """

    DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " ", ""]

    def __init__(
        self,
        chunk_size: int = 1000,
        overlap: int = 100,
        separators: list[str] | None = None,
    ) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.separators = separators or self.DEFAULT_SEPARATORS

    def _split_with_separator(self, text: str, separator: str) -> list[str]:
        """Split text by separator, keeping non-empty parts."""
        if separator:
            parts = text.split(separator)
        else:
            parts = list(text)
        return [p for p in parts if p.strip()]

    def _merge_splits(self, splits: list[str], separator: str) -> list[str]:
        """Merge small splits into chunks of target size, with overlap."""
        chunks: list[str] = []
        current_parts: list[str] = []
        current_size = 0

        for split in splits:
            split_size = len(split)

            if current_size + split_size + len(separator) > self.chunk_size and current_parts:
                # Flush current chunk
                chunks.append(separator.join(current_parts))
                # Keep overlap
                while current_parts and current_size > self.overlap:
                    removed = current_parts.pop(0)
                    current_size -= len(removed) + len(separator)

            current_parts.append(split)
            current_size += split_size + len(separator)

        if current_parts:
            chunks.append(separator.join(current_parts))

        return chunks

    def _recursive_split(self, text: str, separators: list[str]) -> list[str]:
        """Recursively split text using the separator hierarchy."""
        separator = separators[0]
        next_separators = separators[1:]

        splits = self._split_with_separator(text, separator)

        good_splits: list[str] = []
        oversized: list[str] = []

        for split in splits:
            if len(split) <= self.chunk_size:
                good_splits.append(split)
            elif next_separators:
                # Recursively split oversized chunks
                sub_splits = self._recursive_split(split, next_separators)
                good_splits.extend(sub_splits)
            else:
                # Can't split further; keep as is
                good_splits.append(split)

        return self._merge_splits(good_splits, separator)

    def chunk(self, text: str, metadata: dict[str, Any] | None = None) -> list[Chunk]:
        """Split text using recursive separator strategy."""
        meta = metadata or {}
        raw_chunks = self._recursive_split(text, self.separators)

        chunks = []
        char_pos = 0
        for idx, content in enumerate(raw_chunks):
            if not content.strip():
                continue
            start = text.find(content[:50], char_pos)
            if start == -1:
                start = char_pos
            end = start + len(content)
            char_pos = max(0, end - self.overlap)
            chunks.append(self._make_chunk(content, idx, start, end, meta, "recursive"))

        return chunks


class SemanticChunker(ChunkingStrategy):
    """
    Semantic chunking that splits based on topic/meaning shifts.

    Uses embedding similarity between consecutive sentences to detect
    semantic boundaries. Best for: Content-aware chunking of long documents.
    """

    def __init__(
        self,
        breakpoint_threshold: float = 0.3,
        min_chunk_size: int = 100,
        max_chunk_size: int = 2000,
        embedding_fn: Any | None = None,
    ) -> None:
        self.breakpoint_threshold = breakpoint_threshold
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size
        self._embedding_fn = embedding_fn or self._simple_embedding
        self._sentence_splitter = re.compile(r"(?<=[.!?])\s+")

    @staticmethod
    def _simple_embedding(text: str) -> list[float]:
        """Simple hash-based mock embedding for demonstration."""
        import hashlib
        import struct
        h = hashlib.sha256(text.encode()).digest()
        floats = struct.unpack("8f", h[:32])
        norm = sum(x * x for x in floats) ** 0.5
        return [x / norm for x in floats] if norm > 0 else list(floats)

    @staticmethod
    def _cosine_similarity(v1: list[float], v2: list[float]) -> float:
        """Compute cosine similarity between two vectors."""
        dot = sum(a * b for a, b in zip(v1, v2))
        n1 = sum(a * a for a in v1) ** 0.5
        n2 = sum(b * b for b in v2) ** 0.5
        if n1 == 0 or n2 == 0:
            return 0.0
        return dot / (n1 * n2)

    def chunk(self, text: str, metadata: dict[str, Any] | None = None) -> list[Chunk]:
        """Split text at semantic boundaries detected by embedding similarity."""
        meta = metadata or {}
        sentences = self._sentence_splitter.split(text)
        sentences = [s.strip() for s in sentences if s.strip()]

        if len(sentences) <= 1:
            if text.strip():
                return [self._make_chunk(text, 0, 0, len(text), meta, "semantic")]
            return []

        # Embed all sentences
        embeddings = [self._embedding_fn(s) for s in sentences]

        # Find semantic breakpoints
        boundaries = [0]
        for i in range(1, len(sentences)):
            similarity = self._cosine_similarity(embeddings[i - 1], embeddings[i])
            if similarity < self.breakpoint_threshold:
                boundaries.append(i)
        boundaries.append(len(sentences))

        chunks: list[Chunk] = []
        idx = 0
        char_pos = 0

        for b in range(len(boundaries) - 1):
            start_sent = boundaries[b]
            end_sent = boundaries[b + 1]
            group = sentences[start_sent:end_sent]
            content = " ".join(group)

            # Enforce size limits
            if len(content) > self.max_chunk_size:
                # Fall back to fixed-size splitting
                sub_chunker = FixedSizeChunker(self.max_chunk_size, overlap=50)
                for sub in sub_chunker.chunk(content, meta):
                    chunks.append(self._make_chunk(sub.content, idx, char_pos,
                                                    char_pos + len(sub.content), meta, "semantic"))
                    char_pos += len(sub.content)
                    idx += 1
                continue

            if len(content) < self.min_chunk_size and chunks:
                # Merge tiny chunks with previous
                prev = chunks[-1]
                merged = prev.content + " " + content
                chunks[-1] = self._make_chunk(merged, prev.chunk_index,
                                               prev.start_char, char_pos + len(content), meta, "semantic")
            elif content.strip():
                chunk_start = text.find(content[:30], char_pos)
                if chunk_start == -1:
                    chunk_start = char_pos
                chunks.append(self._make_chunk(content, idx, chunk_start,
                                               chunk_start + len(content), meta, "semantic"))
                idx += 1

            char_pos += len(content) + 1

        return chunks


class MarkdownChunker(ChunkingStrategy):
    """
    Markdown-aware chunking that splits on header boundaries.

    Best for: Technical documentation, README files, structured markdown.
    """

    def __init__(
        self,
        max_chunk_size: int = 2000,
        include_parent_headers: bool = True,
    ) -> None:
        self.max_chunk_size = max_chunk_size
        self.include_parent_headers = include_parent_headers
        self._header_pattern = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)

    def chunk(self, text: str, metadata: dict[str, Any] | None = None) -> list[Chunk]:
        """Split markdown at header boundaries."""
        meta = metadata or {}
        matches = list(self._header_pattern.finditer(text))

        if not matches:
            return RecursiveChunker(self.max_chunk_size).chunk(text, meta)

        chunks = []
        header_stack: list[str] = []
        idx = 0

        for i, match in enumerate(matches):
            level = len(match.group(1))
            header_text = match.group(2)
            section_start = match.start()
            section_end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            content = text[section_start:section_end].strip()

            # Update header hierarchy
            while len(header_stack) >= level:
                header_stack.pop()
            header_stack.append(header_text)

            if self.include_parent_headers and len(header_stack) > 1:
                breadcrumb = " > ".join(header_stack[:-1])
                chunk_meta = {**meta, "section_path": breadcrumb, "header": header_text}
            else:
                chunk_meta = {**meta, "header": header_text}

            # Split large sections further
            if len(content) > self.max_chunk_size:
                sub_chunker = RecursiveChunker(self.max_chunk_size)
                for sub in sub_chunker.chunk(content, chunk_meta):
                    chunks.append(self._make_chunk(sub.content, idx, section_start,
                                                    section_end, chunk_meta, "markdown"))
                    idx += 1
            elif content:
                chunks.append(self._make_chunk(content, idx, section_start,
                                                section_end, chunk_meta, "markdown"))
                idx += 1

        return chunks


# ---------------------------------------------------------------------------
# Factory function
# ---------------------------------------------------------------------------

def get_chunker(
    strategy: str = "recursive",
    chunk_size: int = 1000,
    overlap: int = 100,
    **kwargs: Any,
) -> ChunkingStrategy:
    """
    Factory function to create a chunking strategy by name.

    Args:
        strategy: One of 'fixed', 'sentence', 'recursive', 'semantic', 'markdown'
        chunk_size: Target chunk size in characters
        overlap: Overlap between consecutive chunks
        **kwargs: Additional strategy-specific parameters

    Returns:
        Configured chunking strategy instance
    """
    strategies: dict[str, type[ChunkingStrategy]] = {
        "fixed": FixedSizeChunker,
        "sentence": SentenceChunker,
        "recursive": RecursiveChunker,
        "semantic": SemanticChunker,
        "markdown": MarkdownChunker,
    }

    if strategy not in strategies:
        raise ValueError(f"Unknown strategy '{strategy}'. Choose from: {list(strategies)}")

    cls = strategies[strategy]
    if strategy in ("fixed", "recursive"):
        return cls(chunk_size=chunk_size, overlap=overlap, **kwargs)  # type: ignore[call-arg]
    elif strategy == "markdown":
        return cls(max_chunk_size=chunk_size, **kwargs)  # type: ignore[call-arg]
    return cls(**kwargs)  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    SAMPLE_TEXT = """
    Artificial intelligence has transformed how we build software systems.
    Modern AI agents can plan, execute, and adapt to complex tasks autonomously.
    They use tools like web search, code execution, and database queries.

    The key to effective agents is proper memory management.
    Short-term memory handles the current conversation context.
    Long-term memory stores knowledge across sessions for persistent learning.
    Episodic memory records past interactions for contextual reasoning.

    Retrieval-Augmented Generation (RAG) is one of the most important patterns.
    It combines semantic search with language generation.
    By retrieving relevant context before generating, RAG reduces hallucinations.
    This makes agents more reliable and grounded in facts.
    """

    for strategy_name in ["fixed", "sentence", "recursive", "semantic"]:
        chunker = get_chunker(strategy_name, chunk_size=300, overlap=50)
        chunks = chunker.chunk(SAMPLE_TEXT, metadata={"source": "demo.txt"})
        print(f"\n{'='*50}")
        print(f"Strategy: {strategy_name.upper()} → {len(chunks)} chunks")
        for c in chunks[:2]:
            print(f"  Chunk {c.chunk_index}: {len(c.content)} chars | "
                  f"~{c.token_estimate} tokens | '{c.content[:60]}...'")
