"""Connection to the quiz server.

The only module that makes HTTP requests: login, categories, requesting a question,
downloading voice audio, submitting an answer and status. It knows nothing about AI.

API reference: project_readme.pdf ("The Million Token Question").
"""
from __future__ import annotations

import io
import os
import time
from urllib.parse import urljoin

import numpy as np
import requests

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

BASE = "https://mai-nlp-course.usi.ch"
TIMEOUT = 5.0            # seconds the client waits for a server response
SAFE_RATE_TIME = 1.1    # minimum seconds between question requests (rate limit: 60/min)
AUDIO_SAMPLE_RATE = 16_000  # Parakeet and the other ASR models expect 16 kHz


class QuizClientAPI(QuizClient):
    """Talks to the quiz server over HTTPS.

    All calls go through one requests.Session, which keeps the login cookie
    (``quiz_auth``).  Credentials are resolved from the environment by default,
    but can be passed explicitly for tests or notebooks.
    """

    def __init__(
        self,
        username: str | None = None,
        password: str | None = None,
        *,
        base_url: str = BASE,
        timeout: float = TIMEOUT,
        rate_limit: float = SAFE_RATE_TIME,
    ):
        self.username = username or os.environ.get("MTQ_USERNAME")
        self.password = password or os.environ.get("MTQ_PASSWORD")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.rate_limit = rate_limit
        self.session = requests.Session()
        self._last_question_request = 0.0

    # --- low-level helpers -------------------------------------------------

    def _request(
        self,
        method: str,
        path: str,
        json: dict | None = None,
        *,
        timeout: float | None = None,
    ) -> dict:
        """Send one request and return the JSON body, or raise ``QuizError``."""
        response = self.session.request(
            method,
            self.base_url + path,
            json=json,
            timeout=self.timeout if timeout is None else timeout,
        )
        try:
            body = response.json() if response.content else {}
        except ValueError:  # e.g. a 5xx without a JSON body
            body = {}
        if response.status_code >= 400:
            raise QuizError(
                response.status_code,
                body.get("code") or body.get("error") or "unknown",
                body,
            )
        return body

    def download_audio(self, path: str, timeout: float | None = None) -> bytes:
        """Download one raw audio recording over the logged-in session."""
        response = self.session.get(
            urljoin(self.base_url + "/", path),
            timeout=self.timeout if timeout is None else timeout,
        )
        if response.status_code >= 400:
            try:
                body = response.json() if response.content else {}
            except ValueError:  # e.g. a 5xx without a JSON body
                body = {}
            raise QuizError(
                response.status_code,
                body.get("code") or body.get("error") or "unknown",
                body,
            )
        return response.content

    @staticmethod
    def _load_audio(data: bytes) -> np.ndarray:
        """Decode audio bytes to a mono float32 waveform at 16 kHz."""
        import librosa  # lazy: only voice mode needs audio decoding

        waveform, _ = librosa.load(io.BytesIO(data), sr=AUDIO_SAMPLE_RATE, mono=True)
        return waveform

    # --- API calls ---------------------------------------------------------

    def login(self, username: str | None = None, password: str | None = None) -> dict:
        """Log in; the server sets the session cookie, valid for 8 hours."""
        self.username = username or self.username
        self.password = password or self.password
        if not self.username or not self.password:
            raise ValueError("Set MTQ_USERNAME and MTQ_PASSWORD, or pass credentials.")
        return self._request(
            "POST",
            "/api/auth/login",
            {"username": self.username, "password": self.password},
        )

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
        # Respect the rate limit: at most one question request every rate_limit seconds.
        wait = self.rate_limit - (time.monotonic() - self._last_question_request)
        if wait > 0:
            time.sleep(wait)
        self._last_question_request = time.monotonic()

        try:
            served = self._request(
                "POST",
                "/api/challenge/questions",
                {"category": category, "mode": mode},
            )
        except QuizError as error:
            if error.code != "question_pending":
                raise
            served = error.body.get("pending") or error.body
            # The pending question's clock is still running.

        # Count down on our own monotonic clock instead of comparing timestamps
        # (the laptop clock may be off).
        local_deadline = time.monotonic() + served["remainingMs"] / 1000
        return ServedQuestion.from_dict(served, local_deadline=local_deadline)

    def fetch_audio(self, question: Question, timeout: float | None = None) -> AudioQuestion:
        """Download and decode the recordings of a voice question and its options.

        Every waveform is mono float32 at 16 kHz, ready for an ASR model.
        """
        if not question.audio_url:
            raise ValueError("question has no audio; request it with mode='voice'")

        options: list[AudioOption] = []
        for option in sorted(question.options, key=lambda item: item.id):
            if not option.audio_url:
                raise ValueError(f"option {option.id} has no audio")
            options.append(
                AudioOption(
                    id=option.id,
                    audio=self._load_audio(self.download_audio(option.audio_url, timeout)),
                )
            )

        return AudioQuestion(
            id=question.id,
            category=question.category,
            audio=self._load_audio(self.download_audio(question.audio_url, timeout)),
            options=options,
        )

    def answer(self, question_id: QuestionId, option_id: int) -> AnswerResult:
        """Submit an answer (option id 0-3). Only the first answer to a question counts."""
        path = f"/api/challenge/questions/{question_id}/answer"
        try:
            body = self._request("POST", path, {"optionId": int(option_id)})
        except QuizError as error:
            if error.code == "already_answered":  # our first answer arrived
                body = error.body
            else:
                raise
        return AnswerResult.from_dict(body)
