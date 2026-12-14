"""Quiz clients and their typed responses."""

from .api import QuizClientAPI
from .base import QuizClient, QuizError
from .local import QuizClientLocal
from .models import (
    AnswerResult,
    AudioOption,
    AudioQuestion,
    Category,
    Option,
    Question,
    QuestionId,
    Round,
    Score,
    Scoring,
    ServedQuestion,
    Status,
)

__all__ = [
    "AnswerResult",
    "AudioOption",
    "AudioQuestion",
    "Category",
    "Option",
    "Question",
    "QuestionId",
    "QuizClient",
    "QuizClientAPI",
    "QuizClientLocal",
    "QuizError",
    "Round",
    "Score",
    "Scoring",
    "ServedQuestion",
    "Status",
]
