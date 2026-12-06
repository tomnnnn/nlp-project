"""General-purpose BM25 indexing and search over plain text documents.

    index = BM25Index(["the first document", "the second document"])
    hits = index.search("second", k=1)

``build_index``/``index`` and ``search`` are thin function wrappers for callers
that prefer a functional style.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, Sequence

from .types import SearchHit

STOPWORDS = set("""
a an the and or of to in on at by for from with as is are was were be been
being do does did has have had it its this that these those which what who
whom whose where when why how following below given named called would could
should can will question answer options option correct choose select
""".split())


def terms(text: str) -> list[str]:
    """Lowercase word tokens, with a small English stopword list removed."""
    words = re.findall(r"[^\W_]+(?:['’][^\W_]+)*", text.casefold())
    return [word for word in words if word not in STOPWORDS]


@dataclass
class BM25Index:
    """An in-memory BM25 index over a sequence of strings."""

    documents: Sequence[str]
    k1: float = 1.2
    b: float = 0.75
    term_frequencies: list[Counter[str]] = field(init=False, repr=False)
    lengths: list[int] = field(init=False, repr=False)
    document_frequency: Counter[str] = field(init=False, repr=False)
    average_length: float = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.documents = list(self.documents)
        self.term_frequencies = [Counter(terms(document)) for document in self.documents]
        self.lengths = [sum(frequencies.values()) for frequencies in self.term_frequencies]
        self.average_length = (
            sum(self.lengths) / len(self.lengths) if self.lengths else 0.0
        )
        self.document_frequency = Counter(
            term for frequencies in self.term_frequencies for term in frequencies
        )

    def scores(self, query: str) -> list[float]:
        """Score every document against ``query``."""
        if not self.documents or not self.average_length:
            return [0.0] * len(self.documents)

        query_terms = set(terms(query))
        if not query_terms:
            return [0.0] * len(self.documents)

        count = len(self.documents)
        scores = []
        for frequencies, length in zip(self.term_frequencies, self.lengths):
            score = 0.0
            for term in query_terms:
                frequency = frequencies[term]
                if not frequency:
                    continue
                document_frequency = self.document_frequency[term]
                idf = math.log1p(
                    (count - document_frequency + 0.5) / (document_frequency + 0.5)
                )
                denominator = frequency + self.k1 * (
                    1 - self.b + self.b * length / self.average_length
                )
                score += idf * frequency * (self.k1 + 1) / denominator
            scores.append(score)
        return scores

    def search(self, query: str, k: int | None = None) -> list[SearchHit]:
        """Return positive-scoring documents, best first."""
        hits = [
            SearchHit(index, score)
            for index, score in enumerate(self.scores(query))
            if score > 0
        ]
        hits.sort(key=lambda hit: hit.score, reverse=True)
        return hits if k is None else hits[:k]


def index(documents: Iterable[str], **kwargs) -> BM25Index:
    """Build a BM25 index from any iterable of documents."""
    return BM25Index(list(documents), **kwargs)


build_index = index


def search(index: BM25Index, query: str, k: int | None = None) -> list[SearchHit]:
    """Search an existing BM25 index."""
    return index.search(query, k=k)


__all__ = ["BM25Index", "STOPWORDS", "build_index", "index", "search", "terms"]
