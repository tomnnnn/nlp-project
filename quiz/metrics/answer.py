"""Metric functions for ``dspy.Evaluate``."""

from __future__ import annotations

import re
from typing import Iterable


def coerce_option(value, valid_ids: Iterable[int] | None = None) -> int | None:
    """Turn a prediction into an option ID, or ``None`` if it is invalid."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        candidate = value
    elif isinstance(value, float) and value.is_integer():
        candidate = int(value)
    elif isinstance(value, str):
        match = re.search(r"-?\d+", value)
        if match is None:
            return None
        candidate = int(match.group())
    else:
        return None

    if valid_ids is not None and candidate not in set(valid_ids):
        return None
    return candidate


def answer_accuracy(example, prediction, trace=None) -> float:
    """1.0 when the predicted option is valid and matches the answer key."""
    valid_ids = getattr(example, "option_ids", None)
    choice = coerce_option(getattr(prediction, "answer", None), valid_ids)
    return float(choice is not None and choice == int(example.answer))
