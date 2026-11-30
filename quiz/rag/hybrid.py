"""Hybrid retriever: combine several retrievers (e.g. BM25 + dense) into one ranking.

BM25 is good at exact names and rare words, dense search at meaning and synonyms.
Their scores are on different scales (BM25: 0..~30, cosine: -1..1), so we combine
ranks instead of scores with Reciprocal Rank Fusion (RRF):

    rrf_score(chunk) = sum over retrievers of 1 / (rrf_k + rank of the chunk in that retriever)

A chunk ranked high by both retrievers wins; one ranked high by only one still counts.
rrf_k = 60 is the usual default (from the original RRF paper).
"""
from __future__ import annotations

from .base import Chunk, Retriever


class HybridRetriever(Retriever):
    def __init__(self, retrievers: list[Retriever], candidates: int = 50, rrf_k: int = 60):
        self.retrievers = retrievers
        self.candidates = candidates  # how many results to take from each retriever
        self.rrf_k = rrf_k

    def search(self, query: str, k: int = 5, tags: list[str] | None = None) -> list[Chunk]:
        """Return the k chunks with the highest RRF score, best first; score = RRF score."""
        fused: dict[str, Chunk] = {}
        for retriever in self.retrievers:
            results = retriever.search(query, k=max(k, self.candidates), tags=tags)
            for rank, chunk in enumerate(results, start=1):
                if chunk.chunk_id not in fused:
                    chunk.score = 0.0
                    fused[chunk.chunk_id] = chunk
                fused[chunk.chunk_id].score += 1.0 / (self.rrf_k + rank)
        return sorted(fused.values(), key=lambda c: c.score, reverse=True)[:k]
