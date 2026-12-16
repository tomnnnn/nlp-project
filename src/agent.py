import copy
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout

from calculator import calculate, formula_check_kind, refine_calculation, signed_representation_question
from config import CONFIG
import models
from models import model_call
from planner import choose_title_action
from prompts import (ANSWER_POLICY, FACT_FINAL_POLICY, FINAL_POLICY, answer_only,
                     final_context, messages, question_text)
from state import DeadlineExpired, QuestionState
from wikipedia import offline_lookup, title_lookup

ALL_TOOLS = ("wikipedia", "calculator")

_agent_pool = ThreadPoolExecutor(max_workers=1)
_agent_future = None
_agent_launch_lock = threading.Lock()


def agent_ready():
    return _agent_future is None or _agent_future.done()


def wait_until_ready(timeout=None):
    """Wait for the previous agent worker before requesting the next question."""
    if _agent_future is not None:
        _agent_future.result(timeout=timeout)


def wikipedia_agreement(question, original_prompt, state):
    """Return the option both rotated-order prompts agree on, else None."""
    options = question["options"]
    ids = [str(option["id"]) for option in options]
    system, user = original_prompt
    prefix = user["content"].removesuffix(question_text(question))
    picks = []
    for shift in (1, -1):
        rotated = dict(zip(ids, options[shift:] + options[:shift]))
        presented = "\n".join(f"{shown}: {option['text']}" for shown, option in rotated.items())
        content = prefix + question["text"] + "\n\n" + presented
        prompt = [system, {**user, "content": content}]
        raw = model_call("order_agreement", prompt, state, 4, choices=[*ids, "keep"])
        picks.append(rotated[raw]["id"] if raw in rotated else None)
    return picks[0] if picks[0] is not None and picks[0] == picks[1] else None


def agent_worker(question, state, tools=ALL_TOOLS, offline_retriever=None):
    tools = tuple(tools)
    try:
        initial = answer_only(question, ANSWER_POLICY, "", state, "initial")
        state.publish(initial, initial=True)

        history, searches = [], set()
        wikipedia_prompt = None
        for round_number in range(1, CONFIG["max_tool_calls"] + 1):
            state.check()
            action = choose_title_action(question, history, searches, state, tools=tools)
            if action["tool"] == "finish":
                if "answer_id" in action:
                    state.publish(action["answer_id"])
                state.record(stage="finish", **action)
                break

            if action["tool"] == "wikipedia" and state.remaining() <= CONFIG["final_reserve_seconds"]:
                break
            state.record(stage="tool_call", round=round_number, **action)
            if action["tool"] == "calculator":
                observation = {"expression": action["expression"], "value": calculate(action["expression"])}
                state.record(stage="calculator", **observation)
                extra = final_context({"previous_results": history, "calculator": observation})
                state.publish(answer_only(question, FINAL_POLICY, extra, state, "final"))
                break

            searches.add(action["query"].casefold())
            if offline_retriever is None:
                observation = title_lookup(question, action, state, round_number)
            else:
                observation = offline_lookup(question, action, state, round_number, offline_retriever)
            history.append(observation)
            state.record(stage="wikipedia", **observation)
            if observation["passages"] or observation["facts"]:
                facts = [fact for obs in history for fact in obs["facts"]]
                extra = final_context({"previous_results": history, "facts": facts})
                ids = [option["id"] for option in question["options"]]
                wikipedia_prompt = messages(FACT_FINAL_POLICY, question, extra, evidence_first=True)
                raw = model_call("final", wikipedia_prompt, state, 4, choices=[*ids, "keep"])
                if raw != "keep" and raw not in {str(i) for i in ids}:
                    raise ValueError("Expected an option ID or keep.")
                if raw != "keep":
                    state.publish(int(raw))
                    break
            if state.remaining() <= CONFIG["final_reserve_seconds"]:
                break

        with state.lock:
            state.v9_prediction = state.best

        planner_used_calculator = any(
            (event["stage"] == "tool_call" and event["tool"] == "calculator")
            or (event["stage"] == "action_rejected" and '"calculator"' in event["raw"])
            for event in state.trace
        )
        if "calculator" in tools and (
            planner_used_calculator or signed_representation_question(question) or formula_check_kind(question)
        ):
            refine_calculation(question, state)

        with state.lock:
            state.base_prediction = state.best
            state.base_seconds = time.monotonic() - state.started

        calculator_path = any(event["stage"] in {"calculator", "calculator_decision", "calc_tool_rejected"}
                              for event in state.trace)
        if calculator_path:
            state.agreement = "calculator"
        elif wikipedia_prompt is None or not any(obs["passages"] for obs in history):
            state.agreement = "no_wikipedia_passages"
        else:
            try:
                agreed = wikipedia_agreement(question, wikipedia_prompt, state)
                if agreed is not None:
                    state.publish(agreed)
                state.agreement = "agreed" if agreed is not None else "baseline_on_disagreement"
            except DeadlineExpired:
                state.agreement = "agreement_deadline"
                raise

        with state.lock:
            if not state.cancel.is_set():
                state.status = "complete"
    except DeadlineExpired:
        with state.lock:
            state.status = "deadline"
    except Exception as error:
        state.record(stage="error", error=f"{type(error).__name__}: {error}")
        with state.lock:
            if not state.cancel.is_set():
                state.status = "error"


def solve(question, budget_seconds=None, tools=None, offline_retriever=None):
    """Return prediction plus trace; never requests or submits a course question."""
    global _agent_future
    public = {k: copy.deepcopy(question[k]) for k in ("id", "text", "options")}
    ids = [o["id"] for o in public["options"]]
    if not ids or any(type(i) is not int for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("Options need unique integer IDs.")
    seconds = CONFIG["budget_seconds"] if budget_seconds is None else float(budget_seconds)
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("The remaining budget must be positive and finite.")
    tools = ALL_TOOLS if tools is None else tuple(tools)
    state = QuestionState(seconds)
    with _agent_launch_lock:
        if not agent_ready():
            raise RuntimeError("Previous worker is finishing; wait before requesting another question.")
        future = _agent_future = _agent_pool.submit(agent_worker, public, state, tools, offline_retriever)
    try:
        future.result(timeout=state.remaining())
    except FutureTimeout:
        with state.lock:
            state.cancel.set()
            state.status = "deadline"
    with state.lock:
        elapsed = time.monotonic() - state.started
        base_prediction, base_seconds = state.base_prediction, state.base_seconds
        if base_seconds is None:
            base_prediction, base_seconds = state.best, elapsed
        result = {"id": public["id"], "question": public, "prediction": state.best,
                  "base_prediction": base_prediction, "base_seconds": base_seconds,
                  "agreement": state.agreement, "variant": "agreement",
                  "initial_prediction": state.initial,
                  "v9_prediction": state.v9_prediction if state.v9_prediction is not None else state.best,
                  "status": state.status,
                  "seconds": elapsed,
                  "trace": copy.deepcopy(state.trace)}
    return result


def warm_up():
    """Run one synthetic model call before starting the timed quiz evaluation."""
    if not agent_ready():
        raise RuntimeError("The previous worker is still finishing.")
    question = {"id": "warmup", "text": "What is 1 + 1?",
                "options": [{"id": 0, "text": "2"}, {"id": 1, "text": "3"}]}
    state = QuestionState(60)
    print(f"Warming up {models.loaded_model_id()} (no Wikipedia calls)...", flush=True)
    raw = answer_only(question, ANSWER_POLICY, "", state, "warmup")
    seconds = time.monotonic() - state.started
    print(f"Warm-up completed in {seconds:.2f}s; option ID: {raw}", flush=True)
    return {"seconds": seconds, "prediction": raw}
