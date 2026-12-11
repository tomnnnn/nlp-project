"""RAG solver backed by the local corpus from the ``rag-local`` branch."""

from __future__ import annotations

import logging

import dspy

from quiz import config
from quiz.rag.offline import format_chunks, get_offline_retriever
from quiz.solvers.rag import AnswerWithEvidence, WriteSearchQuery

logger = logging.getLogger(__name__)


class OfflineRAGSolver(dspy.Module):
    """Write a search query, retrieve local passages, then answer with evidence."""

    def __init__(
        self,
        retriever=None,
        passages: int = config.OFFLINE_PASSAGES,
        max_chars: int = config.OFFLINE_MAX_CHARS,
    ):
        super().__init__()
        self.retriever = retriever
        self.passages = passages
        self.max_chars = max_chars
        self.make_query = dspy.Predict(WriteSearchQuery)
        self.answer = dspy.ChainOfThought(AnswerWithEvidence)

    def _retriever(self):
        if self.retriever is None:
            self.retriever = get_offline_retriever()
        return self.retriever

    def forward(self, question: str):
        query = self.make_query(question=question).query
        query = " ".join(query.replace('"', " ").split()) or question
        try:
            chunks = self._retriever().search(query, k=self.passages)
        except Exception as error:  # retrieval must not lose a live question
            logger.warning("Offline retrieval failed: %s", error)
            chunks = []
        evidence = format_chunks(chunks, self.max_chars) or "No offline evidence was found."
        return self.answer(question=question, evidence=evidence)
