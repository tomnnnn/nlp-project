"""Solvers are DSPy modules with the same input: a formatted question."""

from __future__ import annotations

from typing import Any

from quiz.solvers.agent import AgentSolver
from quiz.solvers.base import AnswerQuestion
from quiz.solvers.baseline import BaselineSolver
from quiz.solvers.rag import RAGSolver

SOLVERS = {
    "baseline": BaselineSolver,
    "rag": RAGSolver,
    "agent": AgentSolver,
}


def build_solver(name: str, **kwargs: Any):
    """Instantiate a solver by its short name."""
    try:
        solver = SOLVERS[name]
    except KeyError:
        raise ValueError(f"Unknown solver {name!r}; choose from {', '.join(sorted(SOLVERS))}") from None
    return solver(**kwargs)


__all__ = [
    "SOLVERS",
    "AgentSolver",
    "AnswerQuestion",
    "BaselineSolver",
    "RAGSolver",
    "build_solver",
]
