"""Base class and shared response types for quiz clients.

Both the HTTPS client and the local client implement this interface, so the game
loop and the solvers work with the same objects either way.
"""
from abc import ABC, abstractmethod

from .models import (
    AnswerResult,
    AudioQuestion,
    Category,
    Question,
    QuestionId,
    ServedQuestion,
    Status,
)


class QuizError(Exception):
    """An error response from the server, e.g. 409 question_pending or 410 category_exhausted."""

    def __init__(self, status: int, code: str, body: dict):
        super().__init__(f"{status} {code}")
        self.status = status
        self.code = code
        self.body = body


class QuizClient(ABC):
    @abstractmethod
    def categories(self) -> list[Category]:
        """The categories of the current round, with question count and remaining."""
        pass

    @abstractmethod
    def status(self) -> Status:
        """The current round, our score and our open question (pending), if any."""
        pass

    @abstractmethod
    def request_question(self, category: str, mode: str = "text") -> ServedQuestion:
        """Request a question. The server's DEADLINE starts the moment it is served.
        If a question is already open, that open question is returned instead.
        """
        pass

    @abstractmethod
    def answer(self, question_id: QuestionId, option_id: int) -> AnswerResult:
        """Submit an answer (option id 0-3). Only the first answer to a question counts."""
        pass

    def fetch_audio(self, question: Question) -> AudioQuestion:
        """Download and decode a voice question's recordings.

        Only clients backed by the quiz server have recordings; the local client
        inherits this default and raises ``NotImplementedError``.
        """
        raise NotImplementedError(f"{type(self).__name__} does not provide audio")

    def download_audio(self, path: str, timeout: float) -> bytes:
        """Download one raw audio recording from the server.

        ``fetch_audio`` is the high-level helper; this lower-level method is used
        when the caller already has an audio URL and its own deadline.
        """
        raise NotImplementedError(f"{type(self).__name__} does not provide audio")
