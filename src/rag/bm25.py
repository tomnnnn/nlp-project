import json
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

import numpy as np

from .base import Chunk, Retriever

TAGS_FILE = "tags.json"


def _stemmer():
    try:
        import Stemmer
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            "BM25 stemming needs PyStemmer, which is an optional dependency. "
            "Install it with `pip install PyStemmer` or "
            '`pip install -e ".[offline]"`, then rebuild the index.'
        ) from error
    return Stemmer.Stemmer("english")


def _index_text(chunk: Chunk) -> str:
    return f"{chunk.title}. {chunk.text}"


class BM25Retriever(Retriever):
    def __init__(self, bm25, tag_positions: dict[str, list[int]]):
        self.bm25 = bm25
        self.tag_positions = tag_positions
        self.stemmer = _stemmer()

    @classmethod
    def build(cls, chunks: Iterable[Chunk]) -> "BM25Retriever":
        """Tokenize chunks and build a BM25 index."""
        import bm25s

        records, texts, tag_positions = [], [], {}
        for i, chunk in enumerate(chunks):
            record = asdict(chunk)
            record.pop("score")
            records.append(record)
            texts.append(_index_text(chunk))
            for tag in chunk.tags:
                tag_positions.setdefault(tag, []).append(i)

        tokens = bm25s.tokenize(texts, stopwords="en", stemmer=_stemmer())
        bm25 = bm25s.BM25()
        bm25.index(tokens)
        bm25.corpus = records
        return cls(bm25, tag_positions)

    def save(self, folder: str | Path) -> None:
        """Save the index, chunks, and tag positions to folder."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.bm25.save(folder, corpus=self.bm25.corpus)
        with open(folder / TAGS_FILE, "w", encoding="utf-8") as f:
            json.dump(self.tag_positions, f)

    @classmethod
    def load(cls, folder: str | Path) -> "BM25Retriever":
        """Load a saved BM25 index with mmap-backed chunk corpus."""
        import bm25s

        folder = Path(folder)
        bm25 = bm25s.BM25.load(folder, load_corpus=True, mmap=True)
        tags_path = folder / TAGS_FILE
        tag_positions = json.loads(tags_path.read_text()) if tags_path.exists() else {}
        return cls(bm25, tag_positions)

    def _tag_mask(self, tags: list[str]) -> np.ndarray:
        mask = np.zeros(len(self.bm25.corpus), dtype=np.float32)
        for tag in tags:
            mask[self.tag_positions.get(tag, [])] = 1.0
        return mask

    def search(self, query: str, k: int = 5, tags: list[str] | None = None) -> list[Chunk]:
        """Return the k best-matching chunks with positive BM25 scores."""
        import bm25s

        corpus_size = len(self.bm25.corpus)
        if corpus_size == 0:
            return []
        k = min(k, corpus_size)
        query_tokens = bm25s.tokenize([query], stopwords="en", stemmer=self.stemmer,
                                      return_ids=False, show_progress=False)
        if not query_tokens[0]:
            return []
        weight_mask = self._tag_mask(tags) if tags else None
        docs, scores = self.bm25.retrieve(query_tokens, k=k, weight_mask=weight_mask,
                                          show_progress=False)
        return [Chunk(**doc, score=float(score))
                for doc, score in zip(docs[0], scores[0])
                if score > 0]
