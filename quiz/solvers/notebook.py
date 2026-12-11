"""The complete pipeline from the final quiz notebook, as one DSPy module.

Order of operations, matching ``agent_worker``/``refine_calculation``:

1. answer once from the question alone (provisional);
2. plan and repeat Wikipedia/Wikidata searches, answering from the evidence;
3. refine with the calculator, signed-add and formula checks;
4. unless a calculator path decided the answer, ask twice with rotated options
   and keep the agreed option.

Each step is itself a DSPy module, so the individual strategies remain
available as separate solvers for ablation.
"""
from __future__ import annotations

import dspy

from quiz.data import parse_formatted_question
from quiz.metrics import coerce_option
from quiz.solvers.agreement import rotated_question
from quiz.solvers.baseline import BaselineSolver
from quiz.solvers.calculator import CalculatorSolver
from quiz.solvers.wikipedia import AnswerFromEvidence, WikipediaSolver
from quiz.tools import looks_calculational


class NotebookSolver(dspy.Module):
    """Run the notebook's search, calculation and agreement pipeline."""

    def __init__(self, max_tool_calls: int = 2, retriever=None):
        super().__init__()
        self.initial = BaselineSolver()
        self.search = WikipediaSolver(
            max_searches=max_tool_calls,
            retriever=retriever,
            start_with_baseline=False,
        )
        self.calculator = CalculatorSolver(start_with_baseline=False)
        self.agree = dspy.Predict(AnswerFromEvidence)

    def _agreement(self, question: str, evidence: str):
        try:
            parse_formatted_question(question)
        except ValueError:
            return None
        picks = []
        for shift in (1, -1):
            rotated, presented_ids, underlying_ids = rotated_question(question, shift)
            try:
                raw = self.agree(question=rotated, evidence=evidence).answer
            except Exception:
                return None
            presented = coerce_option(raw, presented_ids)
            if presented is None:
                return None
            picks.append(underlying_ids[presented_ids.index(presented)])
        return picks[0] if picks[0] == picks[1] else None

    def forward(self, question: str):
        structured = parse_formatted_question(question)
        option_ids = [option.id for option in structured.options]

        try:
            provisional = coerce_option(self.initial(question=question).answer, option_ids)
        except Exception:
            provisional = None

        try:
            searched = self.search(question=question, provisional=provisional)
        except Exception:
            searched = dspy.Prediction(answer=provisional, evidence="", searches=0)
        best = coerce_option(getattr(searched, "answer", None), option_ids)
        if best is None:
            best = provisional

        try:
            refined = (
                self.calculator(question=question, provisional=best)
                if looks_calculational(structured)
                else dspy.Prediction(answer=best, decision="skipped", used_calculator=False)
            )
        except Exception:
            refined = dspy.Prediction(answer=best, decision="failed", used_calculator=False)
        best = coerce_option(getattr(refined, "answer", None), option_ids) or best

        agreed = None
        evidence = getattr(searched, "evidence", "")
        if evidence and not getattr(refined, "used_calculator", False):
            agreed = self._agreement(question, evidence)
            if agreed is not None:
                best = agreed

        return dspy.Prediction(
            answer=best,
            provisional=provisional,
            searched=getattr(searched, "searches", 0),
            calculator=getattr(refined, "decision", ""),
            agreement=agreed,
        )
