"""Read labelled quiz questions and build category-balanced evaluation samples."""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

__all__ = [
    "load_questions",
    "read_questions",
    "stratified_sample",
    "validate_questions",
]


def read_questions(path: str | Path) -> list[dict]:
    """Read a JSONL file of labelled questions."""
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_questions(data, *, allow_holdout: bool = False) -> tuple[list[dict], str]:
    """Load questions from a path or an iterable.

    ``test.jsonl`` is treated as a frozen holdout and requires
    ``allow_holdout=True``.  A bare filename that is not present in the current
    directory is looked up under ``data/eval/``.
    """
    if isinstance(data, (str, Path)):
        path = Path(data)
        if path.name == "test.jsonl" and not allow_holdout:
            raise ValueError("Set allow_holdout=True for a frozen test.jsonl run.")
        if not path.is_file() and path == Path(path.name):
            path = Path("data/eval") / path
        return read_questions(path), path.stem
    return list(data), "local_questions"


def stratified_sample(
    questions: list[dict],
    limit: int | None,
    *,
    seed: int = 42,
) -> list[dict]:
    """Round-robin a sample across categories, preserving deterministic order."""
    if limit is not None and limit < 1:
        raise ValueError("Use a positive limit or None.")
    groups: dict[str, list[dict]] = defaultdict(list)
    rng = random.Random(seed)
    for question in questions:
        groups[question.get("category", question.get("kind", "all"))].append(question)
    for group in groups.values():
        rng.shuffle(group)
    selected: list[dict] = []
    for index in range(max(map(len, groups.values()))):
        selected.extend(
            group[index]
            for _, group in sorted(groups.items())
            if index < len(group)
        )
    return selected[:limit] if limit is not None else selected


def validate_questions(questions: list[dict]) -> None:
    """Check IDs and answer keys before an evaluation starts."""
    if not questions or len({question["id"] for question in questions}) != len(questions):
        raise ValueError("Provide questions with unique IDs.")
    if any(
        question["answer"] not in {option["id"] for option in question["options"]}
        for question in questions
    ):
        raise ValueError("The answer key must refer to an option ID.")
