"""Agent solver: a ReAct loop over online and offline retrieval plus calculation tools."""

from __future__ import annotations

import logging
from typing import Sequence

import dspy

from quiz import config
from quiz.solvers.base import AnswerQuestion
from quiz.solvers.baseline import BaselineSolver
from quiz.tools import make_tools

logger = logging.getLogger(__name__)

# ReAct turns are free-form, unlike the short final answer. Ask for a compact
# thought so a turn does not spend the whole token budget before calling a tool.
ReActAnswer = AnswerQuestion.append_instructions(
    "In each turn, keep `next_thought` to at most two sentences. Do not restate "
    "the question or the options. Call a tool when evidence is missing; when the "
    "answer is ready, call `submit` with exactly one option ID."
)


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
        wiki_retriever=None,
        offline_retriever=None,
        offline_passages: int | None = None,
        offline_max_chars: int | None = None,
        max_iters: int = config.MAX_ITERS,
        fallback: dspy.Module | None = None,
    ):
        super().__init__()
        self.max_iters = max_iters
        if tools is None:
            tools = make_tools(
                tool_names,
                wiki_retriever=wiki_retriever,
                offline_retriever=offline_retriever,
                offline_passages=offline_passages,
                offline_max_chars=offline_max_chars,
            )
        self.tools = tools
        self.fallback = fallback or BaselineSolver()
        self.answer = dspy.ReAct(
            ReActAnswer,
            tools=tools,
            max_iters=max_iters,
        )

    def forward(self, question: str):
        try:
            return self.answer(question=question)
        except Exception as error:
            # A malformed ReAct turn should not throw away an otherwise valid
            # question. Answer directly, without tools, as a last resort.
            logger.warning(
                "ReAct failed (%s: %s); answering directly instead.",
                type(error).__name__,
                error,
            )
            return self.fallback(question=question)
