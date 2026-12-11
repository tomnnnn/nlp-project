"""Load labelled quiz questions as DSPy examples.

The training/evaluation files contain the answer key; solvers only receive the
formatted question. The example keeps ``answer`` and ``option_ids`` as labels.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import dspy

from quiz.client.models import Option, Question

_OPTION_LINE = re.compile(r"^\s*(-?\d+):\s?(.*)$")


def format_question(text: str | None, options: Iterable) -> str:
    """Render a question and its options as ``id: text`` lines."""
    rendered = []
    for option in options:
        option_id = getattr(option, "id", None)
        option_text = getattr(option, "text", None)
        if option_id is None and isinstance(option, dict):
            option_id = option["id"]
            option_text = option.get("text")
        rendered.append(f"{option_id}: {option_text or ''}".strip())
    return f"{(text or '').strip()}\n\n" + "\n".join(rendered)


def make_example(row: dict) -> dspy.Example:
    """Convert one JSONL row into a DSPy example with only ``question`` as input."""
    option_ids = tuple(int(option["id"]) for option in row["options"])
    return dspy.Example(
        id=row["id"],
        category=row.get("category", "unknown"),
        question=format_question(row["text"], row["options"]),
        answer=int(row["answer"]),
        option_ids=option_ids,
    ).with_inputs("question")


def parse_formatted_question(question: str) -> Question:
    """Turn a solver input back into a typed question.

    Solvers receive the formatted string that ``dspy.Example`` exposes. Some
    tools (numeric option matching, formula checks) need the structured question,
    so read the trailing ``id: text`` lines and use the rest as the question.
    """
    lines = question.strip("\n").split("\n")
    options: list[Option] = []
    split = len(lines)
    for index in range(len(lines) - 1, -1, -1):
        match = _OPTION_LINE.match(lines[index])
        if match is None:
            break
        options.append(Option(id=int(match.group(1)), text=match.group(2).strip()))
        split = index
    if not options:
        raise ValueError("The question has no 'id: text' option lines.")
    options.reverse()
    return Question(
        id="",
        category="unknown",
        options=options,
        text="\n".join(lines[:split]).strip(),
    )


def load_examples(path: str | Path, limit: int | None = 20) -> list[dspy.Example]:
    """Read a JSONL file and optionally take a stratified sample.

    A plain ``[:limit]`` would return only the first category because the files
    are grouped by category. The sample instead round-robins across categories.
    """
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive, or None for all questions")

    rows = [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError(f"No questions found in {path}")

    examples = [make_example(row) for row in rows]
    if limit is None or limit >= len(examples):
        return examples

    groups: dict[str, list[dspy.Example]] = defaultdict(list)
    for example in examples:
        groups[example.category].append(example)

    selected: list[dspy.Example] = []
    for index in range(max(len(group) for group in groups.values())):
        for category in sorted(groups):
            if index < len(groups[category]) and len(selected) < limit:
                selected.append(groups[category][index])
        if len(selected) == limit:
            break
    return selected
