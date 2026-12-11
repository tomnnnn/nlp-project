"""Option-order agreement check, ported from the final notebook.

The notebook re-asks the same question twice with the options rotated and keeps
the answer only when both rotations select the same underlying option. A model
that merely latches onto an option position changes its pick, while a model that
actually knows the answer stays with the same text.
"""
from __future__ import annotations

import logging

import dspy

from quiz.data import parse_formatted_question
from quiz.metrics import coerce_option
from quiz.solvers.baseline import BaselineSolver

logger = logging.getLogger(__name__)


def rotated_question(question: str, shift: int) -> tuple[str, list[int], list[int]]:
    """Rotate option texts while keeping the presented IDs in order.

    Returns the formatted question, the presented IDs, and for each presented
    ID the original option ID that owns the text. ``shift=1`` moves the last
    text to the front (the notebook's ``options[1:] + options[:1]``).
    """
    structured = parse_formatted_question(question)
    presented_ids = [option.id for option in structured.options]
    rotated = structured.options[shift:] + structured.options[:shift]
    lines = [
        f"{presented_id}: {option.text or ''}"
        for presented_id, option in zip(presented_ids, rotated)
    ]
    return (
        f"{structured.text or ''}\n\n" + "\n".join(lines),
        presented_ids,
        [option.id for option in rotated],
    )


class AgreementSolver(dspy.Module):
    """Run a solver on rotated option orders and keep only a stable answer."""

    def __init__(self, solver: dspy.Module | None = None):
        super().__init__()
        self.solver = solver or BaselineSolver()

    def _ask(self, question: str, option_ids: list[int]):
        try:
            prediction = self.solver(question=question)
        except Exception as error:
            logger.warning("Agreement pass failed: %s", error)
            return None
        return coerce_option(getattr(prediction, "answer", None), option_ids)

    def forward(self, question: str):
        base = self.solver(question=question)
        base_answer = coerce_option(getattr(base, "answer", None))

        picks: list[int | None] = []
        for shift in (1, -1):
            try:
                rotated, presented_ids, underlying_ids = rotated_question(question, shift)
            except ValueError:
                return base
            presented = self._ask(rotated, presented_ids)
            if presented is None:
                picks.append(None)
            else:
                picks.append(underlying_ids[presented_ids.index(presented)])

        agreed = picks[0] if picks[0] is not None and picks[0] == picks[1] else None
        return dspy.Prediction(
            answer=agreed if agreed is not None else base_answer,
            agreement=agreed is not None,
            base=base_answer,
            picks=picks,
        )
