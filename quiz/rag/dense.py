"""General-purpose dense (embedding) indexing and cosine-similarity search.

The default embedder is a SentenceTransformers model, loaded lazily so the rest
of the package does not need PyTorch. Pass ``embed=`` to use any callable that
maps a list of strings to a 2-D array of vectors (for example an API-backed
embedding function), which also makes the index easy to test.

    index = DenseIndex(["the first document", "the second document"])
    hits = index.search("second", k=1)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from quiz import config

from .types import SearchHit

Embedder = Callable[[Sequence[str]], Any]


class SentenceTransformerEmbedder:
    """Lazy wrapper around ``sentence_transformers.SentenceTransformer``."""

    def __init__(
        self,
        model_id: str = config.DENSE_MODEL,
        device: str = config.DENSE_DEVICE,
        batch_size: int = config.DENSE_BATCH_SIZE,
    ):
        self.model_id = model_id
        self.device = device
        self.batch_size = batch_size
        self._model = None

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as error:  # pragma: no cover - depends on extras
                raise ImportError(
                    "Dense retrieval needs sentence-transformers; install it with "
                    '`pip install -e ".[dense]"` or pass a custom embed= callable.'
                ) from error
            self._model = SentenceTransformer(self.model_id, device=self.device)
        vectors = self._model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        return self.encode(texts)


def _normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


@dataclass
class DenseIndex:
    """An in-memory dense index over a sequence of documents."""

    documents: Sequence[str]
    embed: Embedder | None = None
    embeddings: np.ndarray = field(init=False, repr=False)
    embedder: Embedder = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.documents = list(self.documents)
        self.embedder = self.embed or SentenceTransformerEmbedder()
        if not self.documents:
            self.embeddings = np.empty((0, 0), dtype=np.float32)
            return
        matrix = np.asarray(self.embedder(self.documents), dtype=np.float32)
        if matrix.ndim == 1:
            matrix = matrix.reshape(1, -1)
        self.embeddings = _normalize(matrix)

    def scores(self, query: str) -> np.ndarray:
        """Cosine similarity between ``query`` and every document."""
        if not self.documents:
            return np.empty(0, dtype=np.float32)
        vector = np.asarray(self.embedder([query]), dtype=np.float32).reshape(1, -1)
        return self.embeddings @ _normalize(vector)[0]

    def search(self, query: str, k: int | None = None) -> list[SearchHit]:
        """Return documents ordered by cosine similarity."""
        scores = self.scores(query)
        order = np.argsort(-scores)
        if k is not None:
            order = order[:k]
        return [SearchHit(int(i), float(scores[i])) for i in order]


def index(
    documents: Iterable[str],
    embed: Embedder | None = None,
) -> DenseIndex:
    """Build a dense index from any iterable of documents."""
    return DenseIndex(list(documents), embed=embed)


build_index = index


def search(index: DenseIndex, query: str, k: int | None = None) -> list[SearchHit]:
    """Search an existing dense index."""
    return index.search(query, k=k)


__all__ = [
    "DenseIndex",
    "Embedder",
    "SentenceTransformerEmbedder",
    "build_index",
    "index",
    "search",
]
