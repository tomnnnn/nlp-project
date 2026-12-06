"""Wikipedia retrieval on top of the general retrieval backends.

The reusable pieces live in :mod:`quiz.rag.bm25` and :mod:`quiz.rag.dense`.
This module only turns Wikipedia articles into passages, builds the chosen
index for those passages, and optionally reranks the top candidates.
"""

from __future__ import annotations

from typing import Callable, Sequence

from quiz import config
from quiz.rag.bm25 import BM25Index
from quiz.rag.dense import DenseIndex
from quiz.rag.types import SearchHit
from quiz.rag.wikipedia import Wikipedia

SKIP_SECTIONS = {
    "references", "notes", "external links", "see also", "further reading",
}


def chunk_article(article: dict, chunk_words: int, overlap_words: int) -> list[dict]:
    """Split an article section-by-section into overlapping word windows."""
    if not 0 <= overlap_words < chunk_words:
        raise ValueError("overlap_words must be smaller than chunk_words")
    step = chunk_words - overlap_words
    passages = []
    for section, text in article["sections"]:
        if section.casefold() in SKIP_SECTIONS:
            continue
        words = text.split()
        for start in range(0, len(words), step):
            chunk = " ".join(words[start:start + chunk_words])
            if chunk:
                passages.append({
                    "title": article["title"],
                    "url": article["url"],
                    "section": section,
                    "start": start,
                    "text": chunk,
                })
            if start + chunk_words >= len(words):
                break
    return passages


class Reranker:
    """Optional cross-encoder reranker, loaded lazily so plain BM25 has no torch."""

    def __init__(
        self,
        model_id: str = config.RERANKER_MODEL,
        device: str = config.RERANKER_DEVICE,
    ):
        self.model_id = model_id
        self.device = device
        self._model = None
        self._tokenizer = None

    def _load(self):
        if self._model is None:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            self._model = (
                AutoModelForSequenceClassification.from_pretrained(self.model_id)
                .to(self.device)
                .eval()
            )
        return self._model, self._tokenizer

    def score(self, query: str, passages: list[dict]) -> list[dict]:
        import torch

        model, tokenizer = self._load()
        scores = []
        for start in range(0, len(passages), 8):
            batch = passages[start:start + 8]
            inputs = tokenizer(
                [query] * len(batch),
                [f"{p['title']} / {p['section']}\n{p['text']}" for p in batch],
                padding=True,
                truncation="only_second",
                return_tensors="pt",
            ).to(model.device)
            with torch.inference_mode():
                scores.extend(model(**inputs).logits.flatten().cpu().tolist())
        return sorted(
            [{**passage, "rerank_score": score} for passage, score in zip(passages, scores)],
            key=lambda passage: passage["rerank_score"],
            reverse=True,
        )


class WikipediaRetriever:
    """Search Wikipedia, chunk the articles, and select the best passages."""

    def __init__(
        self,
        wiki: Wikipedia | None = None,
        articles_per_search: int = config.ARTICLES_PER_SEARCH,
        chunk_words: int = config.CHUNK_WORDS,
        overlap_words: int = config.OVERLAP_WORDS,
        candidates: int = config.BM25_CANDIDATES,
        passages: int = config.PASSAGES,
        method: str = config.RETRIEVER,
        embed: Callable[[Sequence[str]], object] | None = None,
        rerank: bool = config.RERANK,
        reranker: Reranker | None = None,
    ):
        method = method.lower()
        if method not in {"bm25", "dense"}:
            raise ValueError("method must be 'bm25' or 'dense'")
        self.wiki = wiki or Wikipedia()
        self.articles_per_search = articles_per_search
        self.chunk_words = chunk_words
        self.overlap_words = overlap_words
        self.candidates = candidates
        self.passages = passages
        self.method = method
        self.embed = embed
        self.reranker = (reranker or Reranker()) if rerank else None

    @staticmethod
    def _document(passage: dict) -> str:
        return f"{passage['title']} / {passage['section']}\n{passage['text']}"

    def _search_index(self, query: str, passages: list[dict]) -> list[SearchHit]:
        documents = [self._document(passage) for passage in passages]
        if self.method == "dense":
            index = DenseIndex(documents, embed=self.embed)
        else:
            index = BM25Index(documents)
        # Reranking only needs the top candidates; without it, keep every hit so
        # the overlap filter still has enough passages to choose from.
        limit = self.candidates if self.reranker is not None else None
        return index.search(query, k=limit)

    def search(self, query: str, limit: int | None = None) -> list[dict]:
        """Return the best passages for a query."""
        articles = self.wiki.articles(query, limit=self.articles_per_search)
        passages = [
            passage
            for article in articles
            for passage in chunk_article(article, self.chunk_words, self.overlap_words)
        ]
        if not passages:
            return []

        score_key = "dense_score" if self.method == "dense" else "bm25_score"
        ranked = [
            {**passages[hit.index], score_key: hit.score}
            for hit in self._search_index(query, passages)
        ]
        if self.reranker is not None and ranked:
            ranked = self.reranker.score(query, ranked)

        selected = []
        for passage in ranked:
            # Suppress heavily overlapping windows from the same section.
            duplicate = any(
                passage["url"] == other["url"]
                and passage["section"] == other["section"]
                and abs(passage["start"] - other["start"]) < self.chunk_words
                for other in selected
            )
            if not duplicate:
                selected.append(passage)
            if len(selected) >= (limit or self.passages):
                break
        return selected

    def context(self, query: str, limit: int | None = None) -> str:
        """Format the best passages as evidence for an LM prompt."""
        passages = self.search(query, limit=limit)
        return "\n\n".join(
            f"[{index}] {passage['title']} / {passage['section']}\n{passage['text']}"
            for index, passage in enumerate(passages, 1)
        )
