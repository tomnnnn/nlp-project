"""Smoke tests for the typed quiz client and its local implementation."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from quiz.client import QuizClientLocal, Status


class ModelTests(unittest.TestCase):
    def test_status_round_trip(self):
        payload = {
            "team": "team",
            "round": {
                "id": 7,
                "name": "Rehearsal",
                "status": "open",
                "practice": True,
                "openedAt": "2026-01-02T03:04:05Z",
                "closedAt": None,
            },
            "open": True,
            "timeLimitSec": 30,
            "scoring": {"correct": {"easy": 1}, "wrong": -1, "late": 0, "expired": 0},
            "pending": None,
            "score": {"total": 3, "byCategory": {"science": 3}},
            "serverTime": "2026-01-02T03:04:06Z",
        }
        self.assertEqual(Status.from_dict(payload).to_dict(), payload)


class LocalClientTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name) / "questions.jsonl"
        row = {
            "id": "q1",
            "category": "science",
            "text": "What is 2 + 2?",
            "options": [
                {"id": 0, "text": "3"},
                {"id": 1, "text": "4"},
            ],
            "answer": 1,
        }
        self.path.write_text(json.dumps(row) + "\n", encoding="utf-8")

    def tearDown(self):
        self.directory.cleanup()

    def test_serves_and_grades_one_question(self):
        client = QuizClientLocal(str(self.path), deadline_ms=5000)
        category = client.categories()[0]
        self.assertEqual((category.id, category.remaining), ("science", 1))

        served = client.request_question(category.id)
        self.assertEqual(served.question.id, "q1")
        self.assertEqual(
            served.question.as_solver_question()["options"][1],
            {"id": 1, "text": "4"},
        )

        result = client.answer(served.question.id, 1)
        self.assertEqual((result.outcome, result.correct, result.points), ("correct", True, 1))
        self.assertEqual(client.categories()[0].remaining, 0)


if __name__ == "__main__":
    unittest.main()
