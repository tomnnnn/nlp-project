"""The shared RAG contract: the data we search in, and the interface every retriever implements.

- Document: one whole source text, e.g. one Wikipedia article.
- Chunk:    one piece of a document; this is what we search in and give to the model.
- Retriever: anything that can search, e.g. a local BM25 index or the live Wikipedia API.

Solvers and tools only depend on Retriever.search(), so retrievers can be swapped
without changing the rest of the system (same pattern as quiz.backend and quiz.client).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class Document:
    """One whole source text, e.g. one Wikipedia article."""

    doc_id: str                  # unique id, e.g. "simplewiki/12345"
    title: str                   # e.g. "Inception"
    text: str                    # the full text
    source: str                  # where it comes from, e.g. "simplewiki"
    tags: list[str] = field(default_factory=list)  # e.g. ["entertainment"]; empty until we tag


@dataclass
class Chunk:
    """One piece of a Document. Inherits title, source and tags from its document."""

    chunk_id: str                # unique id, e.g. "simplewiki/12345#3" (chunk no. 3)
    doc_id: str                  # the document it comes from
    title: str
    text: str
    source: str
    tags: list[str] = field(default_factory=list)
    score: float | None = None   # set by a retriever: how well the chunk matched the query


class Retriever(ABC):
    """Common interface for everything that can search for chunks."""

    @abstractmethod
    def search(self, query: str, k: int = 5, tags: list[str] | None = None) -> list[Chunk]:
        """Return the k chunks that best match the query, best first.

        tags=None searches everything; tags=["entertainment"] only searches chunks
        with at least one of the given tags. A retriever without tags may ignore it.
        """
