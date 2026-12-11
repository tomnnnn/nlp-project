"""Agent solver: a ReAct loop over online and offline retrieval plus calculation tools."""

from __future__ import annotations

from typing import Sequence

import dspy

from quiz import config
from quiz.solvers.base import AnswerQuestion
from quiz.tools import make_tools


class AgentSolver(dspy.Module):
    """Let the LM decide when to search, calculate, or simply answer.

    ``tool_names`` selects a subset for experiments, for example
    ``["offline_rag"]``, ``["wikipedia", "wikidata"]`` or both. Passing an
    explicit ``tools`` list bypasses ``make_tools`` entirely.
    """

    def __init__(
        self,
        tools: list[dspy.Tool] | None = None,
        tool_names: Sequence[str] | None = None,
        offline_retriever=None,
        max_iters: int = config.MAX_ITERS,
    ):
        super().__init__()
        self.max_iters = max_iters
        if tools is None:
            tools = make_tools(tool_names, offline_retriever=offline_retriever)
        self.tools = tools
        self.answer = dspy.ReAct(
            AnswerQuestion,
            tools=tools,
            max_iters=max_iters,
        )

    def forward(self, question: str):
        return self.answer(question=question)
