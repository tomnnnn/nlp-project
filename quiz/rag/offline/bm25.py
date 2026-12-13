"""BM25 retriever: classic keyword search over our chunks.

BM25 scores a chunk higher when the query words occur often in it, when those words
are rare in the whole corpus, and when the chunk is short. It understands no meaning
("film" != "movie"), but it is fast, needs no GPU and is strong on names and titles.

Uses the bm25s library. The index is built once (slow), saved to disk and loaded
when the system starts (fast):

    retriever = BM25Retriever.build(load_chunks("data/corpus/simplewiki.jsonl"))
    retriever.save("data/index/bm25_simplewiki")
    ...
    retriever = BM25Retriever.load("data/index/bm25_simplewiki")
    retriever.search("Who directed Inception?", k=5)
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

import numpy as np

from .base import Chunk, Retriever

TAGS_FILE = "tags.json"  # tag -> positions of the chunks that have it (for the tags filter)


def _stemmer():
    """English stemmer: 'directed', 'directing', 'director' -> 'direct'."""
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
    """The text we index: title + chunk text. The title is often the most important
    search word, and many chunks don't name their subject ("It was directed by ...")."""
    return f"{chunk.title}. {chunk.text}"


class BM25Retriever(Retriever):
    """Keyword search over chunks with BM25."""

    def __init__(self, bm25, tag_positions: dict[str, list[int]]):
        # Use build() or load() instead of calling this directly
        self.bm25 = bm25                    # the bm25s index, with the chunks as its corpus
        self.tag_positions = tag_positions  # e.g. {"entertainment": [17, 4512, ...]}
        self.stemmer = _stemmer()

    # --- building and storing the index ------------------------------------

    @classmethod
    def build(cls, chunks: Iterable[Chunk]) -> "BM25Retriever":
        """Tokenize all chunks and build the index (slow: done once)."""
        import bm25s

        records, texts, tag_positions = [], [], {}
        for i, chunk in enumerate(chunks):
            record = asdict(chunk)
            record.pop("score")
            records.append(record)
            texts.append(_index_text(chunk))
            for tag in chunk.tags:
                tag_positions.setdefault(tag, []).append(i)

        # lowercase, drop English stopwords ("the", "is", ...) and stem every word
        tokens = bm25s.tokenize(texts, stopwords="en", stemmer=_stemmer())
        bm25 = bm25s.BM25()
        bm25.index(tokens)
        bm25.corpus = records  # so search results can be turned back into Chunks
        return cls(bm25, tag_positions)

    def save(self, folder: str | Path) -> None:
        """Save the index, the chunks and the tag positions to a folder."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.bm25.save(folder, corpus=self.bm25.corpus)
        with open(folder / TAGS_FILE, "w", encoding="utf-8") as f:
            json.dump(self.tag_positions, f)

    @classmethod
    def load(cls, folder: str | Path) -> "BM25Retriever":
        """Load a saved index (fast). mmap=True reads the chunks from disk on demand
        instead of loading all of them into memory."""
        import bm25s

        folder = Path(folder)
        bm25 = bm25s.BM25.load(folder, load_corpus=True, mmap=True)
        tags_path = folder / TAGS_FILE
        tag_positions = json.loads(tags_path.read_text()) if tags_path.exists() else {}
        return cls(bm25, tag_positions)

    # --- searching ---------------------------------------------------------

    def _tag_mask(self, tags: list[str]) -> np.ndarray:
        """1 for chunks with at least one of the tags, 0 for all others."""
        mask = np.zeros(len(self.bm25.corpus), dtype=np.float32)
        for tag in tags:
            mask[self.tag_positions.get(tag, [])] = 1.0
        return mask

    def search(self, query: str, k: int = 5, tags: list[str] | None = None) -> list[Chunk]:
        """Return the k best-matching chunks, best first, each with its BM25 score."""
        import bm25s

        corpus_size = len(self.bm25.corpus)
        if corpus_size == 0:
            return []
        k = min(k, corpus_size)
        query_tokens = bm25s.tokenize([query], stopwords="en", stemmer=self.stemmer,
                                      return_ids=False, show_progress=False)
        if not query_tokens[0]:  # e.g. the query was only stopwords
            return []
        weight_mask = self._tag_mask(tags) if tags else None
        docs, scores = self.bm25.retrieve(query_tokens, k=k, weight_mask=weight_mask,
                                          show_progress=False)
        return [Chunk(**doc, score=float(score))
                for doc, score in zip(docs[0], scores[0])
                if score > 0]  # score 0 = no query word matched: not a real result
