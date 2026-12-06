"""Baseline: answer directly from the question, with no retrieval or tools."""

from __future__ import annotations

import dspy

from quiz.solvers.base import AnswerQuestion


class BaselineSolver(dspy.Module):
    """A single LM call over the question and its options."""

    def __init__(self, chain_of_thought: bool = False):
        super().__init__()
        self.answer = (
            dspy.ChainOfThought(AnswerQuestion)
            if chain_of_thought
            else dspy.Predict(AnswerQuestion)
        )

    def forward(self, question: str):
        return self.answer(question=question)
