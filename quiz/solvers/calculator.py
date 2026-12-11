"""Calculator-grounded solving, ported from the final quiz notebook.

The notebook uses a calculator for four related jobs:

* extract a free-form arithmetic expression and match its value to a numeric option;
* test each numeric option in an equation with ``check_equation``;
* evaluate signed integer addition in the three common representations;
* run one of three formula checks (average completion time, weak-acid pKa and
  washer volume).

Each strategy is a DSPy module here. The solver starts from a provisional answer,
so a rejected calculation leaves the original prediction intact.
"""
from __future__ import annotations

import json
import logging

import dspy

from quiz.data import parse_formatted_question
from quiz.metrics import coerce_option
from quiz.solvers.base import AnswerQuestion
from quiz.solvers.baseline import BaselineSolver
from quiz.tools import (
    apply_formula_check,
    bit_width_match,
    calculate,
    closest_numeric_option,
    equation_matches,
    formula_check_kind,
    has_fixed_job_order,
    matching_options,
    numeric_options,
    signed_add_result,
    signed_representation_question,
    stated_processing_times,
)

logger = logging.getLogger(__name__)


class PlanCalculation(dspy.Signature):
    """Plan one calculator call for a multiple-choice question.

    Use ``calculator`` for a final numeric expression in the units of the
    options. Use ``check_equation`` to test numeric choices in an equation;
    that expression must contain ``x`` and equal zero exactly when the
    candidate satisfies the original equation.
    """

    question: str = dspy.InputField(desc="The question followed by numbered options.")
    mode: str = dspy.OutputField(desc="calculator or check_equation.")
    expression: str = dspy.OutputField(desc="A restricted-Python arithmetic expression.")


class PlanSignedAdd(dspy.Signature):
    """Extract the width and operands of a signed-integer addition question."""

    question: str = dspy.InputField(desc="The question followed by numbered options.")
    bits: int = dspy.OutputField(desc="The word width in bits.")
    left: str = dspy.OutputField(desc="The left operand as a decimal or 0b-prefixed word.")
    right: str = dspy.OutputField(desc="The right operand as a decimal or 0b-prefixed word.")


class PlanCompletionMean(dspy.Signature):
    """Extract processing durations for an average-completion-time question."""

    question: str = dspy.InputField(desc="The question followed by numbered options.")
    durations: str = dspy.OutputField(desc="Comma-separated processing times, one per job.")


class PlanWeakAcidPka(dspy.Signature):
    """Extract the measured pH and initial concentration of a weak acid."""

    question: str = dspy.InputField(desc="The question followed by numbered options.")
    ph: float = dspy.OutputField(desc="The measured pH.")
    concentration: str = dspy.OutputField(desc="Arithmetic expression for the initial molarity.")


class PlanWasherVolume(dspy.Signature):
    """Describe a solid of revolution as washers perpendicular to its axis."""

    question: str = dspy.InputField(desc="The question followed by numbered options.")
    lower: float = dspy.OutputField(desc="Lower integration bound along the rotation axis.")
    upper: float = dspy.OutputField(desc="Upper integration bound along the rotation axis.")
    outer: str = dspy.OutputField(desc="Outer radius as an expression in t.")
    inner: str = dspy.OutputField(desc="Inner radius as an expression in t.")


class CalculatorSolver(dspy.Module):
    """Use calculator tools to refine or replace a provisional answer."""

    def __init__(self, start_with_baseline: bool = True, attempts: int = 2):
        super().__init__()
        self.start_with_baseline = start_with_baseline
        self.attempts = attempts
        self.initial = BaselineSolver()
        self.plan_calculation = dspy.Predict(PlanCalculation)
        self.plan_signed = dspy.Predict(PlanSignedAdd)
        self.plan_completion = dspy.Predict(PlanCompletionMean)
        self.plan_weak_acid = dspy.Predict(PlanWeakAcidPka)
        self.plan_washer = dspy.Predict(PlanWasherVolume)
        self.answer = dspy.Predict(AnswerQuestion)

    @staticmethod
    def _valid(value, option_ids):
        return coerce_option(value, option_ids)

    def _answer_from_text(self, question: str, evidence: str, option_ids: list[int]):
        try:
            raw = self.answer(question=question + "\n\nEvidence:\n" + evidence).answer
        except Exception as error:
            logger.warning("Calculator final answer failed: %s", error)
            return None
        return self._valid(raw, option_ids)

    def _signed(self, question: str, option_ids: list[int]):
        try:
            plan = self.plan_signed(question=question)
            facts = signed_add_result(int(float(plan.bits)), plan.left, plan.right)
        except Exception as error:  # extraction or tool rejection
            logger.warning("Signed addition rejected: %s", error)
            return None

        within_range = [
            name for name, fact in facts.items() if fact["operands_fit"] and fact["sum_fits"]
        ]
        overflows = [
            name for name, fact in facts.items() if fact["operands_fit"] and not fact["sum_fits"]
        ]
        if not (within_range or overflows):
            return None
        evidence = (
            f"The sum fits in {len(within_range)} representations: "
            f"{', '.join(within_range) or 'none'}. The addition overflows in "
            f"{len(overflows)} representations: {', '.join(overflows) or 'none'}. "
            f"Details: {json.dumps(facts)}"
        )
        return self._answer_from_text(question, evidence, option_ids)

    def _calculation(self, question: str, options, option_ids: list[int]):
        previous, last_value, decision = None, None, "no_comparable_result"
        for attempt in range(1, self.attempts + 1):
            try:
                plan = self.plan_calculation(question=question)
                expression = (plan.expression or "").strip()
                mode = (plan.mode or "").lower()
                if not expression or expression == previous:
                    break
                previous = expression

                if ("equation" in mode or "=" in expression) and "x" in expression:
                    matches, _ = equation_matches(expression, options)
                    if len(matches) == 1:
                        return matches[0], "equation_match"
                    continue

                value = calculate(expression)
                if options:
                    last_value = float(value)
                    matches = matching_options(last_value, options)
                    if len(matches) == 1:
                        return matches[0], "exact" if attempt == 1 else "retry_exact"
                    decision = "no_unique_match"
                else:
                    choice = self._answer_from_text(
                        question, f"Calculator: {expression} = {value}", option_ids
                    )
                    if choice is not None:
                        return choice, "text_match"
            except Exception as error:  # invalid expression: try one more plan
                logger.warning("Calculation rejected: %s", error)

        if last_value is not None and options:
            choice = closest_numeric_option(last_value, options)
            return (choice, "nearest" if choice is not None else "nearest_rejected")
        return None, decision

    def _formula(self, question: str, structured):
        kind = formula_check_kind(structured)
        if kind is None:
            return None
        if kind == "completion_mean" and has_fixed_job_order(structured):
            return None

        attempts = self.attempts if kind == "washer_volume" else 1
        for _ in range(attempts):
            try:
                if kind == "completion_mean":
                    durations = stated_processing_times(structured.text or "")
                    if durations is None:
                        raw = self.plan_completion(question=question).durations
                        durations = [
                            float(value)
                            for value in str(raw).replace(";", ",").split(",")
                            if value.strip()
                        ]
                    plan = {"durations": durations}
                elif kind == "weak_acid_pka":
                    planned = self.plan_weak_acid(question=question)
                    plan = {
                        "ph": float(planned.ph),
                        "concentration": planned.concentration,
                    }
                else:
                    planned = self.plan_washer(question=question)
                    plan = {
                        "lower": float(planned.lower),
                        "upper": float(planned.upper),
                        "outer": planned.outer,
                        "inner": planned.inner,
                    }
                choice, _ = apply_formula_check(kind, structured, plan)
                if choice is not None:
                    return choice
            except Exception as error:
                logger.warning("Formula check rejected: %s", error)
        return None

    def forward(self, question: str, provisional: int | None = None):
        structured = parse_formatted_question(question)
        option_ids = [option.id for option in structured.options]
        options = numeric_options(structured)

        if provisional is None and self.start_with_baseline:
            try:
                provisional = self._valid(self.initial(question=question).answer, option_ids)
            except Exception as error:
                logger.warning("Provisional answer failed: %s", error)

        width = bit_width_match(structured, options)
        if width is not None:
            choice, _, _ = width
            return dspy.Prediction(
                answer=choice,
                decision="bit_width",
                changed=choice != provisional,
                used_calculator=True,
                provisional=provisional,
            )

        choice = None
        decision = "no_comparable_result"
        if signed_representation_question(structured):
            choice = self._signed(question, option_ids)
            decision = "signed_add" if choice is not None else "signed_add_rejected"
        if choice is None:
            choice, decision = self._calculation(question, options, option_ids)
        formula_choice = self._formula(question, structured)
        if formula_choice is not None:
            choice = formula_choice
            decision = "formula"

        used_calculator = choice is not None
        if choice is None:
            choice = provisional
        changed = choice is not None and choice != provisional
        return dspy.Prediction(
            answer=choice,
            decision=decision,
            changed=changed,
            used_calculator=used_calculator,
            provisional=provisional,
        )
