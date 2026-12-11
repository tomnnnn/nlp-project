"""Solvers are DSPy modules with the same input: a formatted question."""

from __future__ import annotations

from typing import Any

from quiz.solvers.agreement import AgreementSolver
from quiz.solvers.agent import AgentSolver
from quiz.solvers.base import AnswerQuestion
from quiz.solvers.baseline import BaselineSolver
from quiz.solvers.calculator import CalculatorSolver
from quiz.solvers.notebook import NotebookSolver
from quiz.solvers.offline_rag import OfflineRAGSolver
from quiz.solvers.rag import RAGSolver
from quiz.solvers.wikipedia import WikipediaSolver

SOLVERS = {
    "baseline": BaselineSolver,
    "rag": RAGSolver,
    "offline_rag": OfflineRAGSolver,
    "agent": AgentSolver,
    "wikipedia": WikipediaSolver,
    "calculator": CalculatorSolver,
    "agreement": AgreementSolver,
    "notebook": NotebookSolver,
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
    "AgreementSolver",
    "AnswerQuestion",
    "BaselineSolver",
    "CalculatorSolver",
    "NotebookSolver",
    "OfflineRAGSolver",
    "RAGSolver",
    "WikipediaSolver",
    "build_solver",
]
