"""Connection to the quiz server.

The only module that makes HTTP requests: login, categories, requesting a question,
downloading voice audio, submitting an answer and status. It knows nothing about AI.

API reference: project_readme.pdf ("The Million Token Question").
"""
from __future__ import annotations

from urllib.parse import urljoin

from .base import QuizClient, QuizError
from .models import (
    AnswerResult,
    AudioOption,
    AudioQuestion,
    Category,
    Question,
    QuestionId,
    ServedQuestion,
    Status,
)

import io
import os
import time

import numpy as np
import requests

BASE = "https://mai-nlp-course.usi.ch"
TIMEOUT = 5            # seconds the client waits for a server response
SAFE_RATE_TIME = 1.1   # minimum seconds between question requests (rate limit: 60/min)
AUDIO_SAMPLE_RATE = 16_000  # Parakeet and the other ASR models expect 16 kHz

class QuizClientAPI(QuizClient):
    """Talks to the quiz server over HTTPS.

    All calls go through one requests.Session, which keeps the login cookie (quiz_auth).
    """

    def __init__(self, username: str | None = None, password: str | None = None):
        # Credentials come from environment variables (or Colab Secrets), never from the code
        self.username = username or os.environ["MTQ_USERNAME"]
        self.password = password or os.environ["MTQ_PASSWORD"]
        self.session = requests.Session()
        self._last_question_request = 0.0  # monotonic time of the last question request

    # --- low-level helpers -------------------------------------------------

    def _request(self, method: str, path: str, json: dict | None = None) -> dict:
        """Send one request and return the JSON body, or raise QuizError on an error status."""
        response = self.session.request(method, BASE + path, json=json, timeout=TIMEOUT)
        try:
            body = response.json() if response.content else {}
        except ValueError:  # e.g. a 5xx without a JSON body
            body = {}
        if response.status_code >= 400:
            raise QuizError(response.status_code, body.get("code") or body.get("error") or "unknown", body)
        return body

    def _request_bytes(self, path: str) -> bytes:
        """Download one binary resource (an audio file) over the logged-in session."""
        response = self.session.get(urljoin(BASE, path), timeout=TIMEOUT)
        if response.status_code >= 400:
            try:
                body = response.json() if response.content else {}
            except ValueError:  # e.g. a 5xx without a JSON body
                body = {}
            raise QuizError(response.status_code, body.get("code") or body.get("error") or "unknown", body)
        return response.content

    @staticmethod
    def _load_audio(data: bytes) -> np.ndarray:
        """Decode audio bytes to a mono float32 waveform at 16 kHz."""
        import librosa  # lazy: only voice mode needs audio decoding

        waveform, _ = librosa.load(io.BytesIO(data), sr=AUDIO_SAMPLE_RATE, mono=True)
        return waveform

    # --- API calls ---------------------------------------------------------

    def login(self) -> dict:
        """Log in; the server sets the session cookie, valid for 8 hours."""
        return self._request("POST", "/api/auth/login",
                             {"username": self.username, "password": self.password})

    def categories(self) -> list[Category]:
        """The categories of the current round, with question count and remaining."""
        body = self._request("GET", "/api/challenge/categories")
        return [Category.from_dict(category) for category in body["categories"]]

    def status(self) -> Status:
        """The current round, our score and our open question (pending), if any."""
        return Status.from_dict(self._request("GET", "/api/challenge/status"))

    def request_question(self, category: str, mode: str = "text") -> ServedQuestion:
        """Request a question. The server's DEADLINE starts the moment it is served.

        If a question is already open (409 question_pending), that open question is
        returned instead.
        """
        # Respect the rate limit: at most one question request every SAFE_RATE_TIME seconds
        wait = SAFE_RATE_TIME - (time.monotonic() - self._last_question_request)
        if wait > 0:
            time.sleep(wait)
        self._last_question_request = time.monotonic()

        try:
            served = self._request("POST", "/api/challenge/questions", {"category": category, "mode": mode})
        except QuizError as e:
            if e.code != "question_pending":
                raise
            served = e.body["pending"]  # same shape as a normal response, clock still running

        # Count down on our own monotonic clock instead of comparing timestamps (our clock may be off)
        local_deadline = time.monotonic() + served["remainingMs"] / 1000
        return ServedQuestion.from_dict(served, local_deadline=local_deadline)

    def fetch_audio(self, question: Question) -> AudioQuestion:
        """Download and decode the recordings of a voice question and its options.

        Every waveform is mono float32 at 16 kHz, ready for ASR.transcribe().
        """
        if not question.audio_url:
            raise ValueError("question has no audio; request it with mode='voice'")

        options: list[AudioOption] = []
        for option in sorted(question.options, key=lambda option: option.id):
            if not option.audio_url:
                raise ValueError(f"option {option.id} has no audio")
            options.append(
                AudioOption(
                    id=option.id,
                    audio=self._load_audio(self._request_bytes(option.audio_url)),
                )
            )

        return AudioQuestion(
            id=question.id,
            category=question.category,
            audio=self._load_audio(self._request_bytes(question.audio_url)),
            options=options,
        )

    def answer(self, question_id: QuestionId, option_id: int) -> AnswerResult:
        """Submit an answer (option id 0-3). Only the first answer to a question counts."""
        path = f"/api/challenge/questions/{question_id}/answer"
        try:
            body = self._request("POST", path, {"optionId": int(option_id)})
        except QuizError as e:
            if e.code == "already_answered":  # our first answer arrived; its outcome is in the body
                body = e.body
            else:
                raise
        return AnswerResult.from_dict(body)
