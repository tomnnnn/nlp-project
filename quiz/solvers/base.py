"""Shared DSPy signatures for the solvers."""

from __future__ import annotations

import dspy


class AnswerQuestion(dspy.Signature):
    """Answer a multiple-choice question.

    The question lists every option as ``id: text``. Choose exactly one option
    ID. Pay attention to NOT, EXCEPT, dates, units, and what is actually asked.
    Return only the option ID, with no explanation.
    """

    question: str = dspy.InputField(desc="The question followed by numbered options.")
    answer: int = dspy.OutputField(desc="The integer ID of the correct option.")
