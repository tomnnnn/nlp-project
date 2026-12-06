"""Agent solver: a ReAct loop over Wikipedia, Wikidata and calculator tools."""

from __future__ import annotations

import dspy

from quiz import config
from quiz.solvers.base import AnswerQuestion
from quiz.tools import make_tools


class AgentSolver(dspy.Module):
    """Let the LM decide when to search, calculate, or simply answer."""

    def __init__(self, tools: list[dspy.Tool] | None = None, max_iters: int = config.MAX_ITERS):
        super().__init__()
        self.max_iters = max_iters
        self.answer = dspy.ReAct(
            AnswerQuestion,
            tools=tools or make_tools(),
            max_iters=max_iters,
        )

    def forward(self, question: str):
        return self.answer(question=question)
