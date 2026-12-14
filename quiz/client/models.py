"""Typed responses of the quiz API.

The server speaks JSON, but the rest of the code should not juggle arbitrary
dictionaries. Both clients return these dataclasses instead, so text and voice
questions, pending questions and answers all have the same shape.

A question is always one of two kinds:
- text:  ``question.text`` and ``option.text`` are set
- voice: ``question.audio_url`` and ``option.audio_url`` are set
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:  # keep numpy out of the import path of text-only clients
    import numpy as np

QuestionId = int | str
Mode = Literal["text", "voice"]


def _parse_time(value: str) -> datetime:
    """Parse the server's UTC ISO 8601 timestamps (they end in ``Z``)."""
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _parse_optional_time(value: str | None) -> datetime | None:
    return None if value is None else _parse_time(value)


def _format_time(value: datetime | None) -> str | None:
    """Serialize a datetime as the UTC ISO 8601 form used by the server."""
    if value is None:
        return None
    return value.isoformat().replace("+00:00", "Z")


@dataclass(frozen=True)
class Option:
    """One answer option, in the server's shuffled order."""

    id: int
    text: str | None = None
    audio_url: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Option:
        return cls(
            id=int(data["id"]),
            text=data.get("text"),
            audio_url=data.get("audio"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "text": self.text, "audio": self.audio_url}


@dataclass(frozen=True)
class Question:
    """The question itself, without timing information."""

    id: QuestionId
    category: str
    options: list[Option]
    mode: Mode = "text"
    text: str | None = None
    audio_url: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Question:
        return cls(
            id=data["id"],
            category=data["category"],
            mode=data.get("mode", "text"),
            text=data.get("text"),
            audio_url=data.get("audio"),
            options=[Option.from_dict(option) for option in data.get("options", [])],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "category": self.category,
            "mode": self.mode,
            "text": self.text,
            "audio": self.audio_url,
            "options": [option.to_dict() for option in self.options],
        }

    def as_solver_question(self) -> dict[str, Any]:
        """Return only the fields accepted by :func:`quiz.solver.solve`."""
        return {
            "id": self.id,
            "text": self.text or "",
            "options": [
                {"id": option.id, "text": option.text or ""}
                for option in self.options
            ],
        }


@dataclass(frozen=True)
class ServedQuestion:
    """A question plus the server's timing information.

    ``local_deadline`` is a ``time.monotonic()`` timestamp, safe to compare with
    ``time.monotonic()`` even when the machine clock is off.
    """

    question: Question
    served_at: datetime
    deadline: datetime
    time_limit_ms: int
    remaining_ms: int
    server_time: datetime
    local_deadline: float

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        local_deadline: float | None = None,
    ) -> ServedQuestion:
        remaining_ms = int(data["remainingMs"])
        return cls(
            question=Question.from_dict(data["question"]),
            served_at=_parse_time(data["servedAt"]),
            deadline=_parse_time(data["deadline"]),
            time_limit_ms=int(data["timeLimitMs"]),
            remaining_ms=remaining_ms,
            server_time=_parse_time(data["serverTime"]),
            local_deadline=(
                local_deadline
                if local_deadline is not None
                else time.monotonic() + remaining_ms / 1000
            ),
        )

    @property
    def expired(self) -> bool:
        return time.monotonic() >= self.local_deadline

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question.to_dict(),
            "servedAt": _format_time(self.served_at),
            "deadline": _format_time(self.deadline),
            "timeLimitMs": self.time_limit_ms,
            "remainingMs": self.remaining_ms,
            "serverTime": _format_time(self.server_time),
        }


@dataclass(frozen=True)
class AudioOption:
    """A decoded option recording: mono float32 at 16 kHz."""

    id: int
    audio: np.ndarray


@dataclass(frozen=True)
class AudioQuestion:
    """A voice question whose recordings have been downloaded and decoded."""

    id: QuestionId
    category: str
    audio: np.ndarray
    options: list[AudioOption]


@dataclass(frozen=True)
class Category:
    """One category of the current round."""

    id: str
    name: str
    description: str = ""
    question_count: int = 0
    remaining: int = 0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Category:
        return cls(
            id=data["id"],
            name=data.get("name", data["id"]),
            description=data.get("description", ""),
            question_count=int(data.get("questionCount", 0)),
            remaining=int(data.get("remaining", 0)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "questionCount": self.question_count,
            "remaining": self.remaining,
        }


@dataclass(frozen=True)
class Score:
    """A score total, optionally split by category or for one category."""

    total: int
    category: int | None = None
    by_category: dict[str, int] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Score:
        return cls(
            total=int(data.get("total", 0)),
            category=int(data["category"]) if data.get("category") is not None else None,
            by_category={
                category: int(points)
                for category, points in (data.get("byCategory") or {}).items()
            },
        )

    def to_dict(self) -> dict[str, Any]:
        result = {"total": self.total, "byCategory": dict(self.by_category)}
        if self.category is not None:
            result["category"] = self.category
        return result


@dataclass(frozen=True)
class Round:
    """The open round, or the latest one."""

    id: int
    name: str
    status: str
    practice: bool
    opened_at: datetime | None = None
    closed_at: datetime | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Round:
        return cls(
            id=int(data["id"]),
            name=data["name"],
            status=data["status"],
            practice=bool(data.get("practice", False)),
            opened_at=_parse_optional_time(data.get("openedAt")),
            closed_at=_parse_optional_time(data.get("closedAt")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "status": self.status,
            "practice": self.practice,
            "openedAt": _format_time(self.opened_at),
            "closedAt": _format_time(self.closed_at),
        }


@dataclass(frozen=True)
class Scoring:
    """Points awarded per outcome in this round."""

    correct: dict[str, int]
    wrong: int
    late: int
    expired: int

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Scoring:
        return cls(
            correct={difficulty: int(points) for difficulty, points in (data.get("correct") or {}).items()},
            wrong=int(data.get("wrong", 0)),
            late=int(data.get("late", 0)),
            expired=int(data.get("expired", 0)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "correct": dict(self.correct),
            "wrong": self.wrong,
            "late": self.late,
            "expired": self.expired,
        }


@dataclass(frozen=True)
class Status:
    """The team's round, score and open question."""

    team: str
    round: Round | None
    is_open: bool
    time_limit_sec: int
    scoring: Scoring
    pending: ServedQuestion | None
    score: Score
    server_time: datetime

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Status:
        pending = data.get("pending")
        return cls(
            team=data.get("team", ""),
            round=Round.from_dict(data["round"]) if data.get("round") else None,
            is_open=bool(data.get("open", False)),
            time_limit_sec=int(data.get("timeLimitSec", 0)),
            scoring=Scoring.from_dict(data.get("scoring", {})),
            pending=ServedQuestion.from_dict(pending) if pending else None,
            score=Score.from_dict(data.get("score", {})),
            server_time=_parse_time(data["serverTime"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "team": self.team,
            "round": self.round.to_dict() if self.round else None,
            "open": self.is_open,
            "timeLimitSec": self.time_limit_sec,
            "scoring": self.scoring.to_dict(),
            "pending": self.pending.to_dict() if self.pending else None,
            "score": self.score.to_dict(),
            "serverTime": _format_time(self.server_time),
        }


@dataclass(frozen=True)
class AnswerResult:
    """The server's judgement of one submitted answer."""

    question_id: QuestionId
    category: str
    outcome: Literal["correct", "wrong", "late"]
    counted: bool
    correct: bool | None
    points: int
    elapsed_ms: int
    time_limit_ms: int
    score: Score
    server_time: datetime

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AnswerResult:
        return cls(
            question_id=data["questionId"],
            category=data["category"],
            outcome=data["outcome"],
            counted=bool(data["counted"]),
            correct=data.get("correct"),
            points=int(data["points"]),
            elapsed_ms=int(data["elapsedMs"]),
            time_limit_ms=int(data["timeLimitMs"]),
            score=Score.from_dict(data.get("score", {})),
            server_time=_parse_time(data["serverTime"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "questionId": self.question_id,
            "category": self.category,
            "outcome": self.outcome,
            "counted": self.counted,
            "correct": self.correct,
            "points": self.points,
            "elapsedMs": self.elapsed_ms,
            "timeLimitMs": self.time_limit_ms,
            "score": self.score.to_dict(),
            "serverTime": _format_time(self.server_time),
        }
