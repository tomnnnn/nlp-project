"""Course API, live text/voice runs and rehearsal catalogue.

This is the course/session half of the final notebook.  It is separate from the
benchmark: evaluation calls :func:`quiz.solver.solve` directly, while a live game
uses :class:`CourseAPI` and :func:`run_course`.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

from quiz import config, llm
from quiz.lookup import prepare_variant_lookup
from quiz.solver import solve
from quiz.state import DeadlineExpired, wait_until_ready

__all__ = [
    "COURSE_BASE",
    "CourseAPI",
    "build_rehearsal_catalog",
    "connect_course",
    "course_status",
    "load_whisper",
    "read_course_log",
    "run_course",
    "save_event",
    "summarize_course",
    "transcribe_course_question",
]

COURSE_BASE = "https://mai-nlp-course.usi.ch"

whisper_model = None
whisper_processor = None


class CourseAPI:
    def __init__(self):
        import requests

        self.session = requests.Session()

    def _call(self, method: str, path: str, body: dict | None = None):
        response = self.session.request(method, COURSE_BASE + path, json=body, timeout=5)
        if response.status_code in (409, 410):
            data = response.json()
            if data.get("code") == "category_exhausted" and path == "/api/challenge/questions":
                return None
            if data.get("code") == "already_answered" and path.endswith("/answer"):
                return data
        response.raise_for_status()
        return response.json()

    def login(self, username: str, password: str) -> None:
        self._call("POST", "/api/auth/login", {"username": username, "password": password})

    def status(self) -> dict:
        return self._call("GET", "/api/challenge/status")

    def categories(self) -> list[dict]:
        return self._call("GET", "/api/challenge/categories")["categories"]

    def question(self, category: str, mode: str):
        return self._call("POST", "/api/challenge/questions", {"category": category, "mode": mode})

    def answer(self, question_id, option_id: int):
        return self._call(
            "POST",
            f"/api/challenge/questions/{question_id}/answer",
            {"optionId": int(option_id)},
        )

    def audio(self, path: str, timeout: float) -> bytes:
        if not re.fullmatch(r"/api/challenge/questions/\d+/(?:options/\d+/)?audio", path):
            raise ValueError(f"Unexpected course audio path: {path}")
        response = self.session.get(COURSE_BASE + path, timeout=timeout)
        response.raise_for_status()
        return response.content


def connect_course() -> CourseAPI:
    import os
    from getpass import getpass

    api = CourseAPI()
    api.login(
        os.environ.get("MTQ_USERNAME") or input("Team username: "),
        os.environ.get("MTQ_PASSWORD") or getpass("Team password: "),
    )
    return api


def course_status(api: CourseAPI) -> None:
    status = api.status()
    round_info = status.get("round") or {}
    print(
        "Round:",
        round_info.get("name"),
        "| open:",
        status["open"],
        "| Rehearsal:",
        round_info.get("practice"),
        "| question pending:",
        bool(status.get("pending")),
    )
    for category in api.categories():
        print(f"{category['id']}: {category['remaining']}/{category['questionCount']} remaining")


def save_event(path: str | Path, row: dict) -> None:
    with Path(path).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_course_log(path: str | Path) -> list[dict]:
    lines = Path(path).read_bytes().splitlines()
    rows = []
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except ValueError:
            if index != len(lines) - 1:
                raise
            print(f"Ignoring a partial final record in {Path(path).name}.", flush=True)
    return rows


def summarize_course(log_path: str | Path) -> dict:
    """Read a saved log, including runs interrupted before the final summary."""
    events = read_course_log(log_path)
    if not events or events[0].get("event") != "run":
        raise ValueError(f"Expected a course run log: {log_path}")
    header = events[0]
    served = {row["id"]: row for row in events if row["event"] == "served"}
    predictions = {
        row["id"]: row.get("decision") or {}
        for row in events
        if row["event"] == "prediction"
    }
    results = {row["id"]: row for row in events if row["event"] == "result"}
    groups: dict[tuple[str, str], list] = defaultdict(list)
    for question_id, row in served.items():
        variant = row.get("variant", header["variant"])
        for category in (row["category"], "all"):
            groups[variant, category].append(question_id)
    summary = {}
    for (variant, category), ids in sorted(groups.items()):
        group = [results[question_id] for question_id in ids if question_id in results]
        outcomes = Counter(row["outcome"] for row in group)
        graded = outcomes["correct"] + outcomes["wrong"]
        elapsed = sorted(
            row["server"]["elapsedMs"] / 1000
            for row in group
            if row.get("server") and row["server"].get("elapsedMs") is not None
        )
        traces = {question_id: predictions.get(question_id, {}).get("trace", []) for question_id in ids}
        lookups = {
            question_id: next(
                (event["status"] for event in trace if event["stage"] == "dataset_lookup"),
                None,
            )
            for question_id, trace in traces.items()
        }
        scored_hits = [
            results[question_id]["outcome"]
            for question_id, status in lookups.items()
            if status == "hit" and question_id in results
        ]
        report = {
            "served": len(ids),
            "graded": graded,
            "correct": outcomes["correct"],
            "accuracy_pct": round(100 * outcomes["correct"] / graded, 2) if graded else None,
            "ungraded": len(ids) - graded,
            "outcomes": dict(outcomes),
            "points": sum(row["points"] for row in group),
            "mean_server_seconds": round(sum(elapsed) / len(elapsed), 2) if elapsed else None,
            "p95_server_seconds": (
                round(elapsed[math.ceil(0.95 * len(elapsed)) - 1], 2) if elapsed else None
            ),
            "max_server_seconds": round(elapsed[-1], 2) if elapsed else None,
        }
        if variant == "dataset_lookup":
            report["lookup"] = dict(Counter(value or "not_run" for value in lookups.values()))
            report["hit_outcomes"] = dict(Counter(scored_hits))
        summary.setdefault(variant, {})[category] = report
        print(variant, category, report)
    return summary


def load_whisper(allow_download: bool = False) -> None:
    from importlib import import_module

    global whisper_model, whisper_processor
    # Check the audio dependency before starting a timed question.
    import_module("scipy.signal")
    if whisper_model is not None:
        return
    import numpy as np
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    settings = {"cache_dir": config.CONFIG["cache_dir"], "local_files_only": not allow_download}
    processor = AutoProcessor.from_pretrained("openai/whisper-base.en", **settings)
    model = (
        AutoModelForSpeechSeq2Seq.from_pretrained("openai/whisper-base.en", **settings)
        .to("cpu")
        .eval()
    )
    audio = processor(
        [np.zeros(16000, dtype=np.float32)],
        sampling_rate=16000,
        return_attention_mask=True,
        return_tensors="pt",
    )
    with torch.inference_mode():
        model.generate(**audio, max_new_tokens=1)
    whisper_processor, whisper_model = processor, model
    print("Whisper ready on CPU.", flush=True)


def transcribe_course_question(question: dict, api: CourseAPI, deadline: float) -> dict:
    import io
    import wave

    import numpy as np
    import torch
    from scipy.signal import resample_poly

    paths = [question["audio"], *(option["audio"] for option in question["options"])]
    recordings = []
    for path in paths:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise DeadlineExpired("No time left to download the audio.")
        with wave.open(io.BytesIO(api.audio(path, timeout=min(5.0, remaining))), "rb") as wav:
            if wav.getnchannels() != 1 or wav.getsampwidth() != 2:
                raise ValueError("Expected a mono 16-bit PCM course recording.")
            rate = wav.getframerate()
            samples = (
                np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float32)
                / 32768
            )
        if rate != 16000:
            factor = math.gcd(16000, rate)
            samples = resample_poly(samples, 16000 // factor, rate // factor)
        recordings.append(samples)

    audio = whisper_processor(
        recordings,
        sampling_rate=16000,
        return_attention_mask=True,
        return_tensors="pt",
    )
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise DeadlineExpired("No time left to transcribe the audio.")
    with torch.inference_mode():
        tokens = whisper_model.generate(**audio, max_new_tokens=200, max_time=remaining)
    transcripts = [
        text.strip()
        for text in whisper_processor.batch_decode(tokens, skip_special_tokens=True)
    ]
    if time.monotonic() >= deadline:
        raise DeadlineExpired("Audio transcription used the remaining time.")
    if len(transcripts) != len(paths) or not all(transcripts):
        raise ValueError("One or more recordings had no transcript.")
    return {
        "id": question["id"],
        "text": transcripts[0],
        "options": [
            {"id": option["id"], "text": text}
            for option, text in zip(question["options"], transcripts[1:])
        ],
    }


def run_course(
    api: CourseAPI,
    *,
    mode: str = "text",
    variant: str | tuple[str, ...] = config.DEFAULT_VARIANT,
    per_category: int | None = 1,
    category_ids=None,
    max_minutes: float | None = 10,
    allow_competition: bool = False,
    allow_audio_download: bool = False,
    output_path=None,
):
    import requests
    from datetime import datetime, timezone

    variants = (variant,) if isinstance(variant, str) else tuple(variant)
    if mode not in {"text", "voice"} or not variants or set(variants) - set(config.VARIANTS):
        raise ValueError("Select text or voice and one or more listed solver variants.")
    if len(set(variants)) != len(variants):
        raise ValueError("Choose distinct solver variants.")
    variant_label = "-".join(variants)
    if (per_category is not None and per_category < 1) or (
        max_minutes is not None and max_minutes <= 0
    ):
        raise ValueError("Use positive limits or None.")
    if not llm.models_loaded():
        raise RuntimeError("Run Load Qwen before requesting course questions.")
    public_lookup = prepare_variant_lookup(variants)
    status = api.status()
    round_info = status.get("round") or {}
    if (
        not status["open"]
        or round_info.get("id") is None
        or (round_info.get("practice") is not True and not allow_competition)
    ):
        raise RuntimeError("Start in an open Rehearsal round, or explicitly allow Competition.")
    if status.get("pending"):
        raise RuntimeError("Your team already has a pending question.")

    categories = {category["id"]: category["remaining"] for category in api.categories()}
    selected = tuple(categories) if category_ids is None else tuple(category_ids)
    if set(selected) - set(categories) or len(set(selected)) != len(selected):
        raise ValueError("Select distinct category IDs shown by course_status().")
    remaining = {
        key: value if per_category is None else min(value, per_category)
        for key, value in categories.items()
        if key in selected
    }
    if not any(remaining.values()):
        print("The selected categories have no remaining questions.")
        return {}
    if mode == "voice":
        load_whisper(allow_download=allow_audio_download)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = Path(output_path or f"quiz_runs/course_{mode}_{variant_label}_{stamp}.jsonl")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "event": "run",
                    "round": round_info,
                    "variant": variant_label,
                    "variants": variants,
                    "mode": mode,
                    "targets": remaining,
                    "max_minutes": max_minutes,
                    "workflow_version": config.CONFIG["workflow_version"],
                    "lookup_fingerprint": public_lookup["fingerprint"] if public_lookup else None,
                }
            )
            + "\n"
        )
    print(f"Live log: {output}", flush=True)
    stop_at = math.inf if max_minutes is None else time.monotonic() + max_minutes * 60
    last_request = -math.inf
    assigned = Counter()
    stopped = False
    try:
        while any(remaining.values()) and not stopped:
            for category, left in remaining.items():
                if not left:
                    continue
                wait_until_ready()
                delay = max(0.0, 1.1 - (time.monotonic() - last_request))
                if time.monotonic() + delay >= stop_at:
                    stopped = True
                    break
                if delay:
                    time.sleep(delay)
                current = api.status()
                if not current["open"] or (current.get("round") or {}).get("id") != round_info.get("id"):
                    print("Round ended or changed.", flush=True)
                    stopped = True
                    break
                if current.get("pending"):
                    print(
                        "An open question already exists. Check Team status before resuming.",
                        flush=True,
                    )
                    stopped = True
                    break
                last_request = time.monotonic()
                if last_request >= stop_at:
                    stopped = True
                    break
                try:
                    served = api.question(category, mode)
                except requests.RequestException as error:
                    save_event(
                        output,
                        {
                            "event": "question_request_failed",
                            "category": category,
                            "reason": str(error),
                        },
                    )
                    print("Question request failed. Check Team status before resuming.", flush=True)
                    stopped = True
                    break
                if served is None:
                    remaining[category] = 0
                    continue

                received = time.monotonic()
                deadline = received + served["remainingMs"] / 1000
                question = served["question"]
                question_id = question["id"]
                remaining[category] -= 1
                current_variant = variants[assigned[category] % len(variants)]
                assigned[category] += 1
                save_event(
                    output,
                    {
                        "event": "served",
                        "id": question_id,
                        "category": category,
                        "variant": current_variant,
                        "served": served,
                    },
                )
                print(f"{category} | question {question_id} | {current_variant}", flush=True)

                decision = None
                reason = None
                try:
                    public = (
                        transcribe_course_question(question, api, deadline - 1.0)
                        if mode == "voice"
                        else question
                    )
                    budget = min(
                        config.CONFIG["budget_seconds"],
                        deadline - 1.0 - time.monotonic(),
                    )
                    if budget <= 0:
                        raise DeadlineExpired("No time left for the solver and submission.")
                    decision = solve(public, budget_seconds=budget, variant=current_variant)
                except (TimeoutError, ValueError, RuntimeError, requests.RequestException) as error:
                    reason = str(error)
                option = decision["prediction"] if decision is not None else None
                save_event(
                    output,
                    {
                        "event": "prediction",
                        "id": question_id,
                        "variant": current_variant,
                        "decision": decision,
                        "reason": reason,
                    },
                )

                feedback, outcome, points = None, "skipped", 0
                if option is not None and time.monotonic() < deadline - 1.0:
                    try:
                        feedback = api.answer(question_id, option)
                        if feedback.get("code") == "already_answered":
                            outcome, points = "already_answered", 0
                        else:
                            outcome, points = feedback["outcome"], feedback["points"]
                    except requests.RequestException as error:
                        outcome, stopped = "submission_unknown", True
                        reason = str(error)
                save_event(
                    output,
                    {
                        "event": "result",
                        "id": question_id,
                        "category": category,
                        "outcome": outcome,
                        "points": points,
                        "server": feedback,
                        "reason": reason,
                        "variant": current_variant,
                    },
                )
                print(f"{category} | {outcome} | {points} points", flush=True)
                if stopped:
                    break
                if outcome == "skipped":
                    time.sleep(max(0.0, deadline - time.monotonic()))
    finally:
        if round_info.get("practice") is True:
            build_rehearsal_catalog(output.parent)
    return summarize_course(output)


def build_rehearsal_catalog(run_dir: str | Path = "quiz_runs") -> dict:
    run_dir = Path(run_dir)
    catalog = {}
    for log in sorted(run_dir.glob("course_*.jsonl")):
        events = read_course_log(log)
        header = next((row for row in events if row.get("event") == "run"), {})
        round_info = header.get("round") or {}
        if round_info.get("practice") is not True:
            continue
        predictions = {row["id"]: row for row in events if row.get("event") == "prediction"}
        results = {row["id"]: row for row in events if row.get("event") == "result"}
        for row in events:
            if row.get("event") != "served":
                continue
            question_id = row["id"]
            served = row["served"]
            original = served["question"]
            prediction = predictions.get(question_id, {})
            decision = prediction.get("decision") or {}
            feedback = results.get(question_id, {})
            question = decision.get("question") or original
            options = question["options"]
            labels = {option["id"]: " ".join(option.get("text", "").split()) for option in options}
            text = " ".join(question.get("text", "").split())
            category = row["category"]
            key_parts = (
                (category, text, sorted(labels.values()))
                if text and all(labels.values())
                else (category, round_info.get("id"), question_id, original.get("mode", "text"))
            )
            key = hashlib.sha256(json.dumps(key_parts, ensure_ascii=False).encode()).hexdigest()
            item = catalog.setdefault(
                key,
                {
                    "id": "rehearsal/" + key[:20],
                    "category": category,
                    "text": question.get("text"),
                    "options": options,
                    "answer": None,
                    "answer_status": "unknown",
                    "observations": [],
                },
            )
            option = next(
                (candidate for candidate in options if candidate["id"] == decision.get("prediction")),
                {},
            )
            outcome = feedback.get("outcome", "ungraded")
            match = [
                candidate["id"]
                for candidate in item["options"]
                if option.get("text")
                and " ".join(candidate.get("text", "").split())
                == " ".join(option["text"].split())
            ]
            if outcome == "correct" and len(match) == 1 and item["answer_status"] != "conflict":
                if item["answer"] is None or item["answer"] == match[0]:
                    item["answer"], item["answer_status"] = match[0], "server_confirmed"
                else:
                    item["answer"], item["answer_status"] = None, "conflict"
            item["observations"].append(
                {
                    "round_id": round_info.get("id"),
                    "question_id": question_id,
                    "mode": original.get("mode", header.get("mode", "text")),
                    "log": log.name,
                    "variant": row.get(
                        "variant", prediction.get("variant", header.get("variant"))
                    ),
                    "selected_option_id": decision.get("prediction"),
                    "selected_text": option.get("text"),
                    "outcome": outcome,
                    "points": feedback.get("points"),
                    "served_at": served.get("servedAt"),
                }
            )

    destination = run_dir / "rehearsal_question_catalog.jsonl"
    temporary = destination.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for item in catalog.values():
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    temporary.replace(destination)
    counts = Counter(item["answer_status"] for item in catalog.values())
    print(f"Catalog: {destination} | {len(catalog)} unique | {dict(counts)}", flush=True)
    return {"path": str(destination), "unique": len(catalog), "labels": dict(counts)}
