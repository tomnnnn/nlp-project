"""Quiz client backed by local JSONL question files.

Used for development and offline evaluation. It emulates the server's responses
with the same dataclasses as the HTTPS client.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from .base import QuizClient, QuizError
from .models import (
    AnswerResult,
    Category,
    Question,
    QuestionId,
    Round,
    Score,
    Scoring,
    ServedQuestion,
    Status,
)


@dataclass
class _OpenQuestion:
    """A local question plus the answer key and timing the server would keep."""

    question: Question
    answer: int
    served_at: datetime
    deadline: datetime
    local_deadline: float


@dataclass
class QuizState:
    round: int
    score: dict[str, int]
    open_question: _OpenQuestion | None
    category_pointers: dict[str, int]


class CategoryError(Exception):
    pass


class QuizClientLocal(QuizClient):
    def __init__(self, path: str, seed: int = 42, deadlineMs: int = 30000):
        """Quiz client that uses local question files."""

        self.path = path
        if not self.path.endswith(".jsonl"):
            raise ValueError("Path must be a .jsonl file")

        with open(path, "r", encoding="utf-8") as f:
            self.data = [json.loads(line) for line in f.readlines()]

        self.categories_ = list(dict.fromkeys(row["category"] for row in self.data))
        self.data_by_category = {
            category: [row for row in self.data if row["category"] == category]
            for category in self.categories_
        }
        self.state = QuizState(
            round=1,
            score={category: 0 for category in self.categories_},
            open_question=None,
            category_pointers={category: 0 for category in self.categories_},
        )
        self.deadlineMs = deadlineMs
        self.opened_at = datetime.now(timezone.utc)

    # --- helpers -----------------------------------------------------------

    @staticmethod
    def _now() -> datetime:
        return datetime.now(timezone.utc)

    @staticmethod
    def _expired(question: _OpenQuestion) -> bool:
        return time.monotonic() >= question.local_deadline

    def _served(self, question: _OpenQuestion) -> ServedQuestion:
        """Build the same response shape the server returns for a question."""
        now = self._now()
        remaining_ms = max(0, int((question.local_deadline - time.monotonic()) * 1000))
        return ServedQuestion(
            question=question.question,
            served_at=question.served_at,
            deadline=question.deadline,
            time_limit_ms=self.deadlineMs,
            remaining_ms=remaining_ms,
            server_time=now,
            local_deadline=question.local_deadline,
        )

    # --- client interface --------------------------------------------------

    def categories(self) -> list[Category]:
        """The categories of the current round, with question count and remaining."""
        return [
            Category(
                id=category,
                name=category.replace("_", " ").title(),
                description="Local evaluation questions",
                question_count=len(self.data_by_category[category]),
                remaining=max(
                    0,
                    len(self.data_by_category[category])
                    - self.state.category_pointers[category],
                ),
            )
            for category in self.categories_
        ]

    def status(self) -> Status:
        """The current round, our score and our open question (pending), if any."""
        record = self.state.open_question
        pending = (
            self._served(record)
            if record is not None and not self._expired(record)
            else None
        )
        return Status(
            team="local",
            round=Round(
                id=self.state.round,
                name="Local",
                status="open",
                practice=True,
                opened_at=self.opened_at,
            ),
            is_open=True,
            time_limit_sec=self.deadlineMs // 1000,
            scoring=Scoring(
                correct={"easy": 1, "medium": 3, "hard": 5},
                wrong=-1,
                late=0,
                expired=0,
            ),
            pending=pending,
            score=Score(
                total=sum(self.state.score.values()),
                by_category=dict(self.state.score),
            ),
            server_time=self._now(),
        )

    def request_question(self, category: str, mode: str = "text") -> ServedQuestion:
        """Request a question. The local deadline starts the moment it is served.

        If a question is already open, that open question is returned instead.
        """
        if mode != "text":
            raise NotImplementedError("the local client only has text questions")

        current = self.state.open_question
        if current is not None and not self._expired(current):
            return self._served(current)

        if category not in self.data_by_category:
            raise ValueError(f"Unknown category {category}")

        pointer = self.state.category_pointers[category]
        questions = self.data_by_category[category]
        if pointer >= len(questions):
            raise QuizError(410, "category_exhausted", {"category": category, "remaining": 0})

        row = questions[pointer]
        self.state.category_pointers[category] += 1

        now = self._now()
        question = _OpenQuestion(
            question=Question.from_dict(row),
            answer=int(row["answer"]),
            served_at=now,
            deadline=now + timedelta(milliseconds=self.deadlineMs),
            local_deadline=time.monotonic() + self.deadlineMs / 1000,
        )
        self.state.open_question = question
        return self._served(question)

    def answer(self, question_id: QuestionId, option_id: int) -> AnswerResult:
        """Submit an answer (option id 0-3). Only the first answer to a question counts."""
        record = self.state.open_question
        if record is None:
            raise ValueError("No open question to answer")
        if record.question.id != question_id:
            raise ValueError(
                f"Question ID {question_id} does not match the open question ID "
                f"{record.question.id}"
            )

        now = self._now()
        on_time = not self._expired(record)
        correct = (int(option_id) == record.answer) if on_time else None
        outcome = "late" if not on_time else ("correct" if correct else "wrong")
        points = 0 if not on_time else (1 if correct else -1)

        category = record.question.category
        self.state.score[category] += points
        self.state.open_question = None

        return AnswerResult(
            question_id=record.question.id,
            category=category,
            outcome=outcome,
            counted=on_time,
            correct=correct,
            points=points,
            elapsed_ms=max(0, int((now - record.served_at).total_seconds() * 1000)),
            time_limit_ms=self.deadlineMs,
            score=Score(
                total=sum(self.state.score.values()),
                category=self.state.score[category],
            ),
            server_time=now,
        )
