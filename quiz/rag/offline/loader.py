"""Load the offline corpus indexes ported from the ``rag-local`` branch.

The retrievers are imported lazily: BM25 needs ``bm25s`` and ``PyStemmer``,
dense search needs ``sentence-transformers``. Importing the rest of the project
therefore works without those optional dependencies.
"""

from __future__ import annotations

from pathlib import Path

from quiz import config

from .base import Retriever

_default_retriever: Retriever | None = None


def _require(path: Path, hint: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(
            f"Offline RAG index not found: {path}. {hint}"
        )
    return path


def load_retriever(
    method: str | None = None,
    *,
    bm25_index: str | Path | None = None,
    dense_index: str | Path | None = None,
) -> Retriever:
    """Load the configured offline retriever (BM25, dense or hybrid)."""
    method = (method or config.OFFLINE_RETRIEVER).lower()
    if method not in {"bm25", "dense", "hybrid"}:
        raise ValueError("offline retriever must be 'bm25', 'dense' or 'hybrid'")

    bm25_path = Path(bm25_index or config.OFFLINE_BM25_INDEX)
    dense_path = Path(dense_index or config.OFFLINE_DENSE_INDEX)

    if method == "bm25":
        from .bm25 import BM25Retriever

        return BM25Retriever.load(_require(
            bm25_path,
            "Build it with `python scripts/build_index.py`.",
        ))
    if method == "dense":
        from .dense import DenseRetriever

        return DenseRetriever.load(_require(
            dense_path,
            "Build it with `python scripts/build_dense_index.py`.",
        ))

    from .bm25 import BM25Retriever
    from .dense import DenseRetriever
    from .hybrid import HybridRetriever

    return HybridRetriever([
        BM25Retriever.load(_require(
            bm25_path,
            "Build it with `python scripts/build_index.py`.",
        )),
        DenseRetriever.load(_require(
            dense_path,
            "Build it with `python scripts/build_dense_index.py`.",
        )),
    ])


def get_offline_retriever() -> Retriever:
    """Return a process-wide cached retriever for tools and solvers."""
    global _default_retriever
    if _default_retriever is None:
        _default_retriever = load_retriever()
    return _default_retriever


def reset_offline_retriever() -> None:
    """Forget the cached retriever (useful after changing the configuration)."""
    global _default_retriever
    _default_retriever = None
