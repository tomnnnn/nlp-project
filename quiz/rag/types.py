"""Typed search results shared by the retrieval backends."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SearchHit:
    """One ranked document: its position in the index and its score."""

    index: int
    score: float
