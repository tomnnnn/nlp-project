"""Query strategies: what we send to the retriever for a multiple-choice question.

Each strategy turns (question text, option texts) into one or more search strings:

- "question":         the question only
- "question+options": the question followed by all four options, in one search
- "per-option":       one search per option: question + that option (4 searches)

The retriever never decides what to search for; the caller picks a strategy. That way
every strategy uses the same retriever and they can be compared fairly.
"""
from __future__ import annotations

from typing import Callable


def question_only(question: str, options: list[str]) -> list[str]:
    return [question]


def question_with_options(question: str, options: list[str]) -> list[str]:
    return [question + " " + " ".join(options)]


def per_option(question: str, options: list[str]) -> list[str]:
    """One query per option, in option order (query i belongs to option i)."""
    return [f"{question} {option}" for option in options]


STRATEGIES: dict[str, Callable[[str, list[str]], list[str]]] = {
    "question": question_only,
    "question+options": question_with_options,
    "per-option": per_option,
}
