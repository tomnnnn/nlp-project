"""Offline retrieval over a local Simple English Wikipedia corpus.

This is the implementation from the ``rag-local`` branch, kept separate from the
online Wikipedia retrievers in :mod:`quiz.rag.retriever`:

    from quiz.rag.offline import BM25Retriever, load_chunks

    retriever = BM25Retriever.load("data/index/bm25_simplewiki")
    retriever.search("Who directed Inception?", k=5)

Build the corpus and indexes with ``scripts/build_corpus.py``,
``scripts/build_index.py`` and ``scripts/build_dense_index.py``.
"""

from .base import Chunk, Document, Retriever
from .corpus import (
    ChunkStore,
    chunk_documents,
    default_chunker,
    load_chunks,
    load_simple_wikipedia,
    save_chunks,
)
from .hybrid import HybridRetriever
from .loader import get_offline_retriever, load_retriever, reset_offline_retriever
from .tool import SearchTool, format_chunks

__all__ = [
    "BM25Retriever",
    "Chunk",
    "ChunkStore",
    "Document",
    "DenseRetriever",
    "HybridRetriever",
    "Retriever",
    "SearchTool",
    "chunk_documents",
    "default_chunker",
    "format_chunks",
    "get_offline_retriever",
    "load_chunks",
    "load_retriever",
    "load_simple_wikipedia",
    "reset_offline_retriever",
    "save_chunks",
]


def __getattr__(name: str):
    """Load the optional retrievers only when someone imports them."""
    if name == "BM25Retriever":
        from .bm25 import BM25Retriever

        return BM25Retriever
    if name == "DenseRetriever":
        from .dense import DenseRetriever

        return DenseRetriever
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
