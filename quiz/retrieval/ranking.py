"""Passage ranking: BM25, optional cross-encoder reranking and overlap filtering."""
from __future__ import annotations

import math
import re
from collections import Counter

from quiz import config
from quiz.formatting import question_text
from quiz.llm import ModelBackend, default_backend

from .wikipedia import chunk_articles

__all__ = ["CrossEncoderReranker", "PassageRanker", "STOPWORDS", "bm25", "terms"]

STOPWORDS = set(
    "a an the and or of to in on at by for from with as is are was were be "
    "which what who where when how following question answer option".split()
)


def terms(text: str) -> list[str]:
    return [term for term in re.findall(r"[^\W_]+", text.casefold()) if term not in STOPWORDS]


def bm25(query: str, passages: list[dict]) -> list[dict]:
    """Rank passages with Okapi BM25 and keep only positive scores."""
    docs = [
        Counter(terms(passage["title"] + " " + passage["section"] + " " + passage["text"]))
        for passage in passages
    ]
    if not docs:
        return []
    lengths = [sum(document.values()) for document in docs]
    average = sum(lengths) / len(docs)
    if not average:
        return []
    document_frequency = Counter(term for document in docs for term in document)
    scored = []
    for passage, document, length in zip(passages, docs, lengths):
        score = 0.0
        for term in set(terms(query)):
            frequency = document[term]
            if frequency:
                idf = math.log1p(
                    (len(docs) - document_frequency[term] + 0.5)
                    / (document_frequency[term] + 0.5)
                )
                score += idf * frequency * 2.2 / (
                    frequency + 1.2 * (0.25 + 0.75 * length / average)
                )
        if score > 0:
            scored.append({**passage, "bm25_score": score})
    return sorted(scored, key=lambda passage: passage["bm25_score"], reverse=True)


class CrossEncoderReranker:
    """Rerank the BM25 candidates with the backend's cross-encoder model."""

    def __init__(self, backend: ModelBackend | None = None):
        self.backend = backend or default_backend()

    def rerank(
        self,
        question: dict,
        focus: str,
        candidates: list[dict],
        state,
    ) -> list[dict]:
        import torch

        model = self.backend.reranker_model
        tokenizer = self.backend.reranker_tokenizer
        if model is None:
            raise RuntimeError("Reranking is enabled but its model has not been loaded.")
        full_query = focus + "\n\n" + question_text(question)
        query_ids = tokenizer.encode(full_query, add_special_tokens=False)
        query_limit = min(
            self.backend.config["reranker_query_tokens"],
            model.config.max_position_embeddings // 2,
        )
        query = tokenizer.decode(query_ids[:query_limit], skip_special_tokens=True)
        state.record(
            stage="rerank_input",
            query=query,
            shortened=len(query_ids) > query_limit,
        )
        scores = []
        for start in range(0, len(candidates), 8):
            state.check()
            batch = candidates[start : start + 8]
            inputs = tokenizer(
                [query] * len(batch),
                [passage["title"] + " / " + passage["section"] + "\n" + passage["text"] for passage in batch],
                padding=True,
                truncation="only_second",
                return_tensors="pt",
            ).to(model.device)
            with torch.inference_mode():
                scores.extend(model(**inputs).logits.flatten().cpu().tolist())
            state.check()
        return sorted(
            [
                {**passage, "rerank_score": score}
                for passage, score in zip(candidates, scores)
            ],
            key=lambda passage: passage["rerank_score"],
            reverse=True,
        )


class PassageRanker:
    """BM25 over article chunks, optional reranking, then overlap suppression."""

    def __init__(
        self,
        backend: ModelBackend | None = None,
        chunk_words: int | None = None,
        overlap_words: int | None = None,
        candidates: int | None = None,
        passages: int | None = None,
        rerank: bool | None = None,
    ):
        self.backend = backend or default_backend()
        self.chunk_words = config.CONFIG["chunk_words"] if chunk_words is None else chunk_words
        self.overlap_words = (
            config.CONFIG["overlap_words"] if overlap_words is None else overlap_words
        )
        self.candidates = (
            config.CONFIG["bm25_candidates"] if candidates is None else candidates
        )
        self.passages = config.CONFIG["passages"] if passages is None else passages
        enabled = config.CONFIG["rerank"] if rerank is None else rerank
        self.reranker = CrossEncoderReranker(self.backend) if enabled else None

    def rank(
        self,
        question: dict,
        query: str,
        focus: str,
        articles: list[dict],
        state,
        round_number: int,
    ) -> list[dict]:
        candidates = bm25(
            focus + " " + query,
            chunk_articles(articles, self.chunk_words, self.overlap_words),
        )[: self.candidates]
        ranked = (
            self.reranker.rerank(question, focus, candidates, state)
            if self.reranker is not None and candidates
            else candidates
        )
        selected = []
        for passage in ranked:
            # Suppress heavily overlapping windows of the same section.
            duplicate = any(
                passage["url"] == other["url"]
                and passage["section"] == other["section"]
                and abs(passage["start"] - other["start"]) < self.chunk_words
                for other in selected
            )
            if not duplicate:
                selected.append({**passage, "id": f"W{round_number}P{len(selected) + 1}"})
            if len(selected) == self.passages:
                break
        state.check()
        return selected
