import threading
import time


class DeadlineExpired(TimeoutError):
    pass


class QuestionState:
    def __init__(self, seconds):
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
        self.trace = []
        self.status = "running"

    def remaining(self):
        return max(0.0, self.deadline - time.monotonic())

    def check(self):
        if self.cancel.is_set() or not self.remaining():
            raise DeadlineExpired("Question budget exhausted.")

    def record(self, **event):
        with self.lock:
            self.trace.append(event)

    def publish(self, answer, initial=False):
        with self.lock:
            self.check()
            self.best = answer
            if initial:
                self.initial = answer
