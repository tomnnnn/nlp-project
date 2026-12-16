from .base import Chunk, Retriever


class HybridRetriever(Retriever):
    """Combine retrievers with reciprocal rank fusion."""

    def __init__(self, retrievers: list[Retriever], candidates: int = 50, rrf_k: int = 60):
        self.retrievers = retrievers
        self.candidates = candidates
        self.rrf_k = rrf_k

    def search(self, query: str, k: int = 5, tags: list[str] | None = None) -> list[Chunk]:
        """Return the k chunks with the highest RRF score, best first."""
        fused: dict[str, Chunk] = {}
        for retriever in self.retrievers:
            results = retriever.search(query, k=max(k, self.candidates), tags=tags)
            for rank, chunk in enumerate(results, start=1):
                if chunk.chunk_id not in fused:
                    chunk.score = 0.0
                    fused[chunk.chunk_id] = chunk
                fused[chunk.chunk_id].score += 1.0 / (self.rrf_k + rank)
        return sorted(fused.values(), key=lambda c: c.score, reverse=True)[:k]
