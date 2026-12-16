from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class Document:
    doc_id: str
    title: str
    text: str
    source: str
    tags: list[str] = field(default_factory=list)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    text: str
    source: str
    tags: list[str] = field(default_factory=list)
    score: float | None = None


class Retriever(ABC):
    @abstractmethod
    def search(self, query: str, k: int = 5, tags: list[str] | None = None) -> list[Chunk]:
        """Return the k best-matching chunks, best first."""
