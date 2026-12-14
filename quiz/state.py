"""Per-question deadlines, trace state and the single agent worker.

The final notebook runs one question at a time on a single GPU.  A question has
a server-imposed deadline, and the model is called from a worker thread so the
course loop can enforce that deadline even while generation is running.
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout

__all__ = [
    "DeadlineExpired",
    "QuestionState",
    "FutureTimeout",
    "agent_ready",
    "submit_agent",
    "wait_until_ready",
]


class DeadlineExpired(TimeoutError):
    """The question budget was exhausted."""


class QuestionState:
    """Mutable state for one question, guarded by a lock."""

    def __init__(self, seconds: float):
        self.started = time.monotonic()
        self.deadline = self.started + seconds
        self.cancel = threading.Event()
        self.lock = threading.Lock()
        self.best = None
        self.initial = None
        self.v9_prediction = None
        self.base_prediction = None
        self.base_seconds = None
        self.agreement = None
        self.trace: list[dict] = []
        self.status = "running"

    def remaining(self) -> float:
        return max(0.0, self.deadline - time.monotonic())

    def check(self) -> None:
        if self.cancel.is_set() or not self.remaining():
            raise DeadlineExpired("Question budget exhausted.")

    def record(self, **event) -> None:
        with self.lock:
            self.trace.append(event)

    def publish(self, answer, initial: bool = False) -> None:
        with self.lock:
            self.check()
            self.best = answer
            if initial:
                self.initial = answer


# The GPU can only run one question at a time.  The executor and its future are
# module-level so ``load_models`` can refuse to reload while a worker is active.
_agent_pool = ThreadPoolExecutor(max_workers=1)
_agent_future = None
_agent_launch_lock = threading.Lock()


def agent_ready() -> bool:
    """Whether a previous question worker has finished."""
    return _agent_future is None or _agent_future.done()


def submit_agent(worker, *args):
    """Submit ``worker(*args)`` if no previous worker is still running."""
    global _agent_future
    with _agent_launch_lock:
        if not agent_ready():
            raise RuntimeError(
                "Previous worker is finishing; wait before requesting another question."
            )
        future = _agent_future = _agent_pool.submit(worker, *args)
    return future


def wait_until_ready(timeout=None) -> None:
    """Call before requesting another question, not after its clock starts."""
    if _agent_future is not None:
        _agent_future.result(timeout=timeout)
