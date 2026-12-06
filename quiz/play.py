"""Play the quiz through a client, using a DSPy solver for each question."""
from __future__ import annotations

import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from quiz import config
from quiz.client import QuizClient, QuizClientAPI, QuizError
from quiz.data import format_question
from quiz.metrics import coerce_option


def play(
    client: QuizClient,
    solver,
    *,
    categories: list[str] | None = None,
    per_category: int | None = 1,
    mode: str = "text",
    output_dir: str | Path | None = None,
) -> dict:
    """Request questions, ask the solver, and submit the first valid answer.

    Only text mode is supported; voice transcription is still a stub.
    """
    if mode != "text":
        raise NotImplementedError("Voice mode has not been ported to the DSPy framework yet.")

    if isinstance(client, QuizClientAPI):
        client.login()

    status = client.status()
    if not status.is_open:
        raise RuntimeError("The quiz round is not open.")
    if status.pending is not None and not status.pending.expired:
        raise RuntimeError("A question is already pending; answer it before starting.")

    available = {category.id: category.remaining for category in client.categories()}
    selected = list(available) if categories is None else list(categories)
    unknown = set(selected) - set(available)
    if unknown:
        raise ValueError(f"Unknown categories: {', '.join(sorted(unknown))}")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = Path(output_dir or config.RUNS_DIR) / f"play_{stamp}.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)

    counts: Counter[str] = Counter()
    with output.open("w", encoding="utf-8") as handle:
        def save(event: dict) -> None:
            handle.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
            handle.flush()

        print(f"Live log: {output}", flush=True)
        for category in selected:
            limit = available[category] if per_category is None else min(per_category, available[category])
            for _ in range(limit):
                try:
                    served = client.request_question(category, mode="text")
                except QuizError as error:
                    if error.code == "category_exhausted":
                        break
                    raise

                question = served.question
                save({
                    "event": "served",
                    "id": question.id,
                    "category": category,
                    "question": question.text,
                    "options": [
                        {"id": option.id, "text": option.text}
                        for option in question.options
                    ],
                })

                started = time.monotonic()
                option = None
                try:
                    prediction = solver(
                        question=format_question(question.text, question.options)
                    )
                    option = coerce_option(
                        getattr(prediction, "answer", None),
                        [item.id for item in question.options],
                    )
                    save({
                        "event": "prediction",
                        "id": question.id,
                        "prediction": getattr(prediction, "answer", None),
                        "option": option,
                        "data": prediction.toDict() if hasattr(prediction, "toDict") else {},
                        "seconds": time.monotonic() - started,
                    })
                except Exception as error:
                    save({
                        "event": "error",
                        "id": question.id,
                        "error": f"{type(error).__name__}: {error}",
                        "seconds": time.monotonic() - started,
                    })

                if option is None or time.monotonic() >= served.local_deadline:
                    counts["skipped"] += 1
                    save({"event": "skipped", "id": question.id})
                    time.sleep(max(0.0, served.local_deadline - time.monotonic()))
                    continue

                result = client.answer(question.id, option)
                counts[result.outcome] += 1
                save({
                    "event": "result",
                    "id": question.id,
                    "outcome": result.outcome,
                    "points": result.points,
                    "answer": option,
                    "elapsed_ms": result.elapsed_ms,
                })
                print(f"{category} | {result.outcome} | {result.points} points", flush=True)

    summary = {"questions": sum(counts.values()), **counts}
    print(json.dumps(summary, indent=2))
    print(f"Saved: {output.resolve()}")
    return summary
