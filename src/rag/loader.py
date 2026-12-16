from pathlib import Path

from .base import Retriever
from .hybrid import HybridRetriever

_CACHE: dict[tuple, Retriever] = {}


def _require(path: Path, hint: str) -> Path:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Offline RAG index not found: {path}. {hint}")
    return path


def load_retriever(method: str, *, bm25_index, dense_index,
                   candidates: int = 50, rrf_k: int = 60) -> Retriever:
    """Load a cached BM25, dense, or hybrid retriever."""
    method = method.lower()
    if method not in {"bm25", "dense", "hybrid"}:
        raise ValueError("Offline retriever must be 'bm25', 'dense' or 'hybrid'.")
    bm25_path = Path(bm25_index)
    dense_path = Path(dense_index)
    key = (method, str(bm25_path), str(dense_path), candidates, rrf_k)
    if key in _CACHE:
        return _CACHE[key]

    if method == "bm25":
        from .bm25 import BM25Retriever
        retriever = BM25Retriever.load(_require(
            bm25_path, "Build it with `python scripts/build_index.py`."))
    elif method == "dense":
        from .dense import DenseRetriever
        retriever = DenseRetriever.load(_require(
            dense_path, "Build it with `python scripts/build_dense_index.py`."))
    else:
        retriever = HybridRetriever([
            load_retriever("bm25", bm25_index=bm25_path, dense_index=dense_path),
            load_retriever("dense", bm25_index=bm25_path, dense_index=dense_path),
        ], candidates=candidates, rrf_k=rrf_k)
    _CACHE[key] = retriever
    return retriever
