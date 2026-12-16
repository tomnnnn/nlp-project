import json
import math
import re
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import requests

from agent import solve, wait_until_ready
from audio import load_whisper, transcribe_course_question
from config import CONFIG
from models import is_loaded
from state import DeadlineExpired

COURSE_BASE = "https://mai-nlp-course.usi.ch"


def save_event(path, row):
    with Path(path).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


class CourseAPI:
    def __init__(self):
        self.session = requests.Session()

    def _call(self, method, path, body=None):
        response = self.session.request(method, COURSE_BASE + path, json=body, timeout=5)
        if response.status_code in (409, 410):
            data = response.json()
            if data.get("code") == "category_exhausted" and path == "/api/challenge/questions":
                return None
            if data.get("code") == "already_answered" and path.endswith("/answer"):
                return data
        response.raise_for_status()
        return response.json()

    def login(self, username, password):
        self._call("POST", "/api/auth/login", {"username": username, "password": password})

    def status(self):
        return self._call("GET", "/api/challenge/status")

    def categories(self):
        return self._call("GET", "/api/challenge/categories")["categories"]

    def question(self, category, mode):
        return self._call("POST", "/api/challenge/questions", {"category": category, "mode": mode})

    def answer(self, question_id, option_id):
        return self._call("POST", f"/api/challenge/questions/{question_id}/answer", {"optionId": int(option_id)})

    def audio(self, path, timeout):
        if not re.fullmatch(r"/api/challenge/questions/\d+/(?:options/\d+/)?audio", path):
            raise ValueError(f"Unexpected course audio path: {path}")
        response = self.session.get(COURSE_BASE + path, timeout=timeout)
        response.raise_for_status()
        return response.content


def connect_course():
    import os
    from getpass import getpass

    api = CourseAPI()
    api.login(os.environ.get("MTQ_USERNAME") or input("Team username: "),
              os.environ.get("MTQ_PASSWORD") or getpass("Team password: "))
    return api


def course_status(api):
    status = api.status()
    round_info = status.get("round") or {}
    print("Round:", round_info.get("name"), "| open:", status["open"],
          "| Rehearsal:", round_info.get("practice"), "| question pending:", bool(status.get("pending")))
    for category in api.categories():
        print(f"{category['id']}: {category['remaining']}/{category['questionCount']} remaining")


def read_course_log(path):
    """Read JSONL events, ignoring an incomplete final line."""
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


def summarize_course(log_path):
    """Read a saved log and return grouped accuracy, points, and timing summaries."""
    events = read_course_log(log_path)
    if not events or events[0].get("event") != "run":
        raise ValueError(f"Expected a course run log: {log_path}")
    header = events[0]
    served = {r["id"]: r for r in events if r["event"] == "served"}
    results = {r["id"]: r for r in events if r["event"] == "result"}
    groups = defaultdict(list)
    for qid, row in served.items():
        variant = row.get("variant", header["variant"])
        for category in (row["category"], "all"):
            groups[variant, category].append(qid)
    summary = {}
    for (variant, category), ids in sorted(groups.items()):
        group = [results[qid] for qid in ids if qid in results]
        outcomes = Counter(r["outcome"] for r in group)
        graded = outcomes["correct"] + outcomes["wrong"]
        elapsed = sorted(r["server"]["elapsedMs"] / 1000 for r in group
                         if r.get("server") and r["server"].get("elapsedMs") is not None)
        report = {
            "served": len(ids), "graded": graded, "correct": outcomes["correct"],
            "accuracy_pct": round(100 * outcomes["correct"] / graded, 2) if graded else None,
            "ungraded": len(ids) - graded, "outcomes": dict(outcomes),
            "points": sum(r["points"] for r in group),
            "mean_server_seconds": round(sum(elapsed) / len(elapsed), 2) if elapsed else None,
            "p95_server_seconds": round(elapsed[math.ceil(.95 * len(elapsed)) - 1], 2) if elapsed else None,
            "max_server_seconds": round(elapsed[-1], 2) if elapsed else None,
        }
        summary.setdefault(variant, {})[category] = report
        print(variant, category, report)
    return summary


def run_competition(api, *, mode, per_category=None, max_minutes=None, allow_audio_download=False, output_path=None):
    """Run a scored text or voice batch and return its summary."""
    if mode not in {"text", "voice"}:
        raise ValueError("Select text or voice.")
    if (per_category is not None and per_category < 1) or (max_minutes is not None and max_minutes <= 0):
        raise ValueError("Use positive limits or None.")
    if not is_loaded():
        raise RuntimeError("Load the answer model before requesting course questions.")
    status = api.status()
    round_info = status.get("round") or {}
    if not status["open"] or round_info.get("id") is None or round_info.get("practice") is not False:
        raise RuntimeError("The Competition round must be open.")
    if status.get("pending"):
        raise RuntimeError("Your team already has a pending question.")

    categories = {c["id"]: c["remaining"] for c in api.categories()}
    remaining = {key: value if per_category is None else min(value, per_category)
                 for key, value in categories.items()}
    if not any(remaining.values()):
        print("The selected categories have no remaining questions.")
        return {}
    if mode == "voice":
        load_whisper(allow_download=allow_audio_download)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = Path(output_path or f"quiz_runs/course_{mode}_qwen9b_{stamp}.jsonl")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps({"event": "run", "round": round_info, "variant": "agreement", "mode": mode,
                                 "targets": remaining, "max_minutes": max_minutes, "categories": list(categories),
                                 "workflow_version": CONFIG["workflow_version"], "model_id": CONFIG["model_id"]}) + "\n")
    print(f"Live log: {output}", flush=True)
    stop_at = math.inf if max_minutes is None else time.monotonic() + max_minutes * 60
    last_request = -math.inf
    stopped = False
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
                print("An open question already exists. Check Team status before resuming.", flush=True)
                stopped = True
                break
            last_request = time.monotonic()
            if last_request >= stop_at:
                stopped = True
                break
            try:
                served = api.question(category, mode)
            except requests.RequestException as error:
                save_event(output, {"event": "question_request_failed", "category": category, "reason": str(error)})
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
            save_event(output, {"event": "served", "id": question_id, "category": category,
                                "variant": "agreement", "served": served})
            print(f"{category} | question {question_id}", flush=True)

            decision = None
            reason = None
            try:
                public = transcribe_course_question(question, api, deadline - 1.0) if mode == "voice" else question
                budget = min(CONFIG["budget_seconds"], deadline - 1.0 - time.monotonic())
                if budget <= 0:
                    raise DeadlineExpired("No time left for the solver and submission.")
                decision = solve(public, budget_seconds=budget)
            except TimeoutError as error:
                reason = str(error)
            except (ValueError, RuntimeError, requests.RequestException) as error:
                reason, stopped = str(error), True
            option = decision["prediction"] if decision is not None else None
            if option is None and decision is not None and decision.get("status") == "error":
                reason, stopped = "The solver failed before producing an answer.", True
            save_event(output, {"event": "prediction", "id": question_id, "variant": "agreement",
                                "decision": decision, "reason": reason})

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
            save_event(output, {"event": "result", "id": question_id, "category": category,
                                "outcome": outcome, "points": points, "server": feedback, "reason": reason,
                                "variant": "agreement"})
            print(f"{category} | option {option} | {outcome} | {points} points", flush=True)
            if stopped:
                print(f"Run stopped: {reason}", flush=True)
                break
            if outcome == "skipped":
                time.sleep(max(0.0, deadline - time.monotonic()))
    return summarize_course(output)
