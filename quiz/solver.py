"""The quiz-agent solver pipeline from the final notebook.

``solve`` runs one question and returns the prediction at every stage as well as
the full trace.  The benchmark variants stop the same worker after the required
stage, so each reported solver version uses exactly the notebook's code path.
"""
from __future__ import annotations

import copy
import json
import math
import time

from quiz import calculator, config, llm, prompts
from quiz.formatting import final_context, messages
from quiz.lookup import lookup_public_answer, prepare_variant_lookup
from quiz.retrieval.retriever import WikipediaRetriever
from quiz.state import (
    DeadlineExpired,
    FutureTimeout,
    QuestionState,
    submit_agent,
)

__all__ = ["agent_worker", "answer_only", "solve", "warm_up"]

_default_retriever: WikipediaRetriever | None = None


def _retriever() -> WikipediaRetriever:
    global _default_retriever
    if _default_retriever is None:
        _default_retriever = WikipediaRetriever(backend=llm.default_backend())
    return _default_retriever


def answer_only(question: dict, policy: str, extra: str, state: QuestionState, stage: str) -> int:
    """Ask for one option ID and validate it."""
    ids = [option["id"] for option in question["options"]]
    raw = llm.model_call(
        stage,
        messages(policy, question, extra, evidence_first=stage == "final"),
        state,
        4,
        choices=ids,
    )
    if raw not in {str(option_id) for option_id in ids}:
        raise ValueError("The answer was not a valid option ID.")
    return int(raw)


def choose_signed_representation(question: dict, state: QuestionState, plan_tokens: int):
    """Extract a signed addition and ask for the option matching the condition."""
    raw = llm.model_call(
        "signed_routing_plan",
        messages(prompts.FINAL_SIGNED_POLICY, question),
        state,
        plan_tokens,
        schema=prompts.SIGNED_ADD_SCHEMA,
    )
    action = json.loads(raw)
    facts = calculator.signed_add_result(action["bits"], action["left"], action["right"])
    state.record(stage="signed_add", action=action, facts=facts)
    within_range = [
        name for name, fact in facts.items() if fact["operands_fit"] and fact["sum_fits"]
    ]
    overflows = [
        name for name, fact in facts.items() if fact["operands_fit"] and not fact["sum_fits"]
    ]
    if not (within_range or overflows):
        raise ValueError("The extracted operands do not fit the stated word width.")
    evidence = (
        f"The sum fits in {len(within_range)} representations: {', '.join(within_range) or 'none'}. "
        f"The addition overflows in {len(overflows)} representations: {', '.join(overflows) or 'none'}. "
        f"Match the requested condition to an option. Details: {json.dumps(facts)}"
    )
    return answer_only(question, prompts.FINAL_POLICY, evidence, state, "signed_routing_final")


def solve_with_calc_tools(
    question: dict,
    provisional,
    state: QuestionState,
    plan_tokens: int,
):
    """Use calculator, equation and signed-add tools to identify an option."""
    options = calculator.numeric_options(question)
    width_check = calculator.bit_width_match(question, options)
    if width_check is not None:
        option, radix, width = width_check
        state.check()
        state.record(stage="bit_width", radix=radix, bits=width, option=option)
        return option, "bit_width"

    signed_route = calculator.needs_signed_add(question)
    policy, schema = prompts.CALC_TOOL_POLICY, prompts.CALC_TOOL_SCHEMA
    if signed_route:
        policy += "\nUse signed_add. Extract the bit width and the two operands from the question."
        schema = prompts.SIGNED_ADD_SCHEMA
        state.record(stage="route", tool="signed_add")
    previous_action, last_value, text_evidence = None, None, ""
    feedback = ""
    for attempt in range(1, 3):
        try:
            raw = llm.model_call(
                "calc_tool_plan",
                messages(policy, question, feedback),
                state,
                plan_tokens,
                schema=schema,
            )
            action = json.loads(raw)
            if action == previous_action:
                state.record(stage="same_calculation", action=action)
                break
            previous_action = action
            tool = action["tool"]
            if tool == "signed_add":
                facts = calculator.signed_add_result(action["bits"], action["left"], action["right"])
                state.record(stage="signed_add", action=action, facts=facts)
                if not any(fact["operands_fit"] for fact in facts.values()):
                    raise ValueError(
                        "No representation can hold both operands. Recheck their notation and bit width."
                    )
                fits = [
                    name
                    for name, fact in facts.items()
                    if fact["operands_fit"] and fact["sum_fits"]
                ]
                overflows = [
                    name
                    for name, fact in facts.items()
                    if fact["operands_fit"] and not fact["sum_fits"]
                ]
                text_evidence = (
                    f"The addition is within range in {len(fits)} representations: "
                    f"{', '.join(fits) or 'none'}. It overflows in {len(overflows)} representations: "
                    f"{', '.join(overflows) or 'none'}. Match the requested condition to the options. "
                    + json.dumps(facts)
                )
                if not options:
                    answer = answer_only(
                        question, prompts.FINAL_POLICY, text_evidence, state, "calc_tool_final"
                    )
                    return answer, "signed_add"
            elif tool == "check_equation":
                matches, residuals = calculator.equation_matches(action["expression"], options)
                state.record(
                    stage="check_equation",
                    action=action,
                    residuals=residuals,
                    matches=matches,
                )
                if len(matches) == 1:
                    state.check()
                    return matches[0], "equation_match"
                feedback = f"Equation check produced {residuals}. Try a different calculation."
                continue
            elif tool == "calculator":
                value = calculator.calculate(action["expression"])
                state.record(stage="calculator", expression=action["expression"], value=value)
                if options:
                    last_value = float(value)
                    matches = calculator.matching_options(last_value, options)
                    if len(matches) == 1:
                        state.check()
                        return matches[0], "exact" if attempt == 1 else "retry_exact"
                else:
                    text_evidence = f"Calculator: {action['expression']} = {value}"
                feedback = (
                    f"The expression {action['expression']} gave {value} and does not identify "
                    "a unique option. Derive a different expression or use a more specific tool."
                )
                continue
            feedback = "Use an applicable calculator tool to identify a unique option."
        except (ValueError, KeyError, TypeError, SyntaxError, ArithmeticError) as error:
            state.record(stage="calc_tool_rejected", reason=str(error))
            feedback = f"The tool call failed: {error}. Use a different expression or tool."

    if last_value is not None:
        state.check()
        candidate = calculator.closest_numeric_option(last_value, options)
        if candidate is None:
            state.record(stage="nearest_rejected", value=last_value)
            return provisional, "nearest_rejected"
        return candidate, "nearest"
    if text_evidence and not options:
        answer = answer_only(question, prompts.FINAL_POLICY, text_evidence, state, "calc_tool_final")
        return answer, "text_match"
    return provisional, "no_comparable_result"


def check_calculator_formula(
    kind: str,
    question: dict,
    state: QuestionState,
    plan_tokens: int,
    retry: bool = False,
):
    """Run one of the notebook's formula checks and match its value to an option."""
    policy, schema = prompts.FORMULA_CHECKS[kind]
    durations = (
        calculator.stated_processing_times(question["text"])
        if kind == "completion_mean"
        else None
    )
    if durations is not None:
        plan = {"durations": durations}
        state.record(stage="processing_times", durations=durations)
    else:
        if kind == "washer_volume":
            axis = calculator.ROTATION_AXIS.search(question["text"])[1].lower()
            other = "x" if axis == "y" else "y"
            policy += (
                f" Here t is {axis}. At fixed {axis}=t, solve the boundary equations for "
                f"{other}. The radii are measured in that perpendicular direction, and the "
                f"bounds are values of {axis}. Use sqrt(t) for square roots and ** for powers."
            )
            if retry:
                policy += (
                    f" Start again by substituting {axis}=t into each original equation and "
                    f"isolating {other}. Compare the two boundary distances at an interior slice."
                )
        raw = llm.model_call(
            "formula_check_plan",
            messages(policy, question),
            state,
            plan_tokens,
            schema=schema,
        )
        plan = json.loads(raw)
    if kind == "completion_mean":
        value, details = calculator.completion_mean(plan["durations"])
    elif kind == "weak_acid_pka":
        value, details = calculator.weak_acid_pka(
            plan["ph"], float(calculator.calculate(plan["concentration"]))
        )
    else:
        value, details = calculator.washer_volume(
            plan["lower"], plan["upper"], plan["outer"], plan["inner"]
        )
    if not math.isfinite(value):
        raise ValueError("The formula check needs a finite result.")
    state.check()
    matches = calculator.matching_options(value, calculator.numeric_options(question))
    state.record(stage="formula_check", check=kind, value=value, matches=matches, details=details)
    return (matches[0], kind) if len(matches) == 1 else (None, "no_unique_match")


def refine_calculation(question: dict, state: QuestionState) -> None:
    """Use the remaining question budget to check a calculation."""
    if state.remaining() <= config.CONFIG["final_reserve_seconds"]:
        return
    try:
        if calculator.signed_representation_question(question):
            candidate = choose_signed_representation(
                question, state, config.CONFIG["plan_tokens"]
            )
            decision = "signed_add"
        else:
            candidate, decision = solve_with_calc_tools(
                question, state.best, state, config.CONFIG["plan_tokens"]
            )
        if candidate is not None:
            state.publish(candidate)
        state.record(stage="calculator_decision", decision=decision, prediction=state.best)
    except (ValueError, KeyError, SyntaxError, ArithmeticError, TypeError) as error:
        state.record(stage="calc_tool_rejected", reason=str(error))
        return

    kind = calculator.formula_check_kind(question)
    if kind == "completion_mean" and calculator.has_fixed_job_order(question):
        state.record(stage="formula_skipped", reason="fixed job order")
        return
    eligible = decision in {"exact", "retry_exact"} or (
        decision in {"nearest", "nearest_rejected"}
        and kind in {"completion_mean", "weak_acid_pka"}
    )
    if not kind or not eligible:
        return
    for attempt in range(2 if kind == "washer_volume" else 1):
        state.check()
        try:
            candidate, status = check_calculator_formula(
                kind,
                question,
                state,
                config.CONFIG["plan_tokens"],
                retry=attempt > 0,
            )
            state.record(stage="formula_decision", decision=status)
            if candidate is not None:
                state.publish(candidate)
                break
        except (ValueError, KeyError, SyntaxError, ArithmeticError, TypeError) as error:
            state.record(stage="formula_check_rejected", check=kind, reason=str(error))


def agent_worker(question: dict, state: QuestionState, stop_after: str = "agreement") -> None:
    """Run the notebook pipeline, stopping after ``stop_after`` when requested."""
    try:
        initial = answer_only(question, prompts.ANSWER_POLICY, "", state, "initial")
        state.publish(initial, initial=True)
        if stop_after == "initial":
            with state.lock:
                state.v9_prediction = state.best
                state.base_prediction = state.best
                state.base_seconds = time.monotonic() - state.started
                if not state.cancel.is_set():
                    state.status = "complete"
            return

        history, searches = [], set()
        wikipedia_prompt = None
        for round_number in range(1, config.CONFIG["max_tool_calls"] + 1):
            state.check()
            action = prompts.choose_title_action(question, history, searches, state)
            if action["tool"] == "finish":
                if "answer_id" in action:
                    state.publish(action["answer_id"])
                state.record(stage="finish", **action)
                break

            if (
                action["tool"] == "wikipedia"
                and state.remaining() <= config.CONFIG["final_reserve_seconds"]
            ):
                break
            state.record(stage="tool_call", round=round_number, **action)
            if action["tool"] == "calculator":
                observation = {
                    "expression": action["expression"],
                    "value": calculator.calculate(action["expression"]),
                }
                state.record(stage="calculator", **observation)
                extra = final_context({"previous_results": history, "calculator": observation})
                state.publish(
                    answer_only(question, prompts.FINAL_POLICY, extra, state, "final")
                )
                break

            searches.add(action["query"].casefold())
            observation = _retriever().title_lookup(question, action, state, round_number)
            history.append(observation)
            state.record(stage="wikipedia", **observation)
            if observation["passages"] or observation["facts"]:
                facts = [fact for item in history for fact in item["facts"]]
                extra = final_context({"previous_results": history, "facts": facts})
                ids = [option["id"] for option in question["options"]]
                wikipedia_prompt = messages(
                    prompts.FACT_FINAL_POLICY, question, extra, evidence_first=True
                )
                raw = llm.model_call(
                    "final", wikipedia_prompt, state, 4, choices=[*ids, "keep"]
                )
                if raw != "keep" and raw not in {str(option_id) for option_id in ids}:
                    raise ValueError("Expected an option ID or keep.")
                if raw != "keep":
                    state.publish(int(raw))
                    break
            if state.remaining() <= config.CONFIG["final_reserve_seconds"]:
                break

        with state.lock:
            state.v9_prediction = state.best

        if stop_after == "wikipedia":
            with state.lock:
                state.base_prediction = state.best
                state.base_seconds = time.monotonic() - state.started
                if not state.cancel.is_set():
                    state.status = "complete"
            return

        planner_used_calculator = any(
            (event["stage"] == "tool_call" and event["tool"] == "calculator")
            or (event["stage"] == "action_rejected" and '"calculator"' in event["raw"])
            for event in state.trace
        )
        if (
            planner_used_calculator
            or calculator.signed_representation_question(question)
            or calculator.formula_check_kind(question)
        ):
            refine_calculation(question, state)

        with state.lock:
            state.base_prediction = state.best
            state.base_seconds = time.monotonic() - state.started

        if stop_after == "calculator":
            with state.lock:
                if not state.cancel.is_set():
                    state.status = "complete"
            return

        calculator_path = any(
            event["stage"] in {"calculator", "calculator_decision", "calc_tool_rejected"}
            for event in state.trace
        )
        if calculator_path:
            state.agreement = "calculator"
        elif wikipedia_prompt is None or not any(item["passages"] for item in history):
            state.agreement = "no_wikipedia_passages"
        else:
            try:
                agreed = prompts.wikipedia_agreement(question, wikipedia_prompt, state)
                if agreed is not None:
                    state.publish(agreed)
                state.agreement = (
                    "agreed" if agreed is not None else "baseline_on_disagreement"
                )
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


def solve(
    question: dict,
    budget_seconds: float | None = None,
    *,
    variant: str = config.DEFAULT_VARIANT,
):
    """Return the prediction and trace for one question.

    This never requests or submits a course question.  ``variant`` selects how
    far the notebook pipeline runs; see :data:`quiz.config.VARIANTS`.
    """
    if variant not in config.VARIANTS:
        raise ValueError(f"Choose a solver variant from {config.VARIANTS}.")
    public = {key: copy.deepcopy(question[key]) for key in ("id", "text", "options")}
    ids = [option["id"] for option in public["options"]]
    if not ids or any(type(option_id) is not int for option_id in ids) or len(set(ids)) != len(ids):
        raise ValueError("Options need unique integer IDs.")
    seconds = config.CONFIG["budget_seconds"] if budget_seconds is None else float(budget_seconds)
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("The remaining budget must be positive and finite.")
    state = QuestionState(seconds)
    hit = None
    if variant == "dataset_lookup":
        prepared = prepare_variant_lookup((variant,))
        hit, event = lookup_public_answer(public, prepared["index"])
        state.record(**event)
    if hit is not None:
        state.publish(hit)
        state.status = "complete"
    else:
        future = submit_agent(
            agent_worker, public, state, config.STAGE_BY_VARIANT[variant]
        )
        try:
            future.result(timeout=state.remaining())
        except FutureTimeout:
            with state.lock:
                state.cancel.set()
                state.status = "deadline"
    with state.lock:
        elapsed = time.monotonic() - state.started
        base_prediction, base_seconds = state.base_prediction, state.base_seconds
        if base_seconds is None and variant == "agreement":
            base_prediction, base_seconds = state.best, elapsed
        result = {
            "id": public["id"],
            "question": public,
            "prediction": state.best,
            "base_prediction": base_prediction,
            "base_seconds": base_seconds,
            "agreement": state.agreement,
            "variant": variant,
            "initial_prediction": state.initial,
            "v9_prediction": (
                None
                if hit is not None
                else (
                    state.v9_prediction
                    if state.v9_prediction is not None
                    else state.best
                )
            ),
            "status": state.status,
            "seconds": elapsed,
            "trace": copy.deepcopy(state.trace),
        }
    return result


def warm_up() -> dict:
    """One synthetic model call before starting the timed quiz evaluation."""
    from quiz.state import agent_ready

    if not agent_ready():
        raise RuntimeError("The previous worker is still finishing.")
    question = {
        "id": "warmup",
        "text": "What is 1 + 1?",
        "options": [{"id": 0, "text": "2"}, {"id": 1, "text": "3"}],
    }
    # This 60-second startup allowance is separate from the 25-second quiz budget.
    state = QuestionState(60)
    print("Warming up Qwen (no Wikipedia calls)...", flush=True)
    raw = answer_only(question, prompts.ANSWER_POLICY, "", state, "warmup")
    seconds = time.monotonic() - state.started
    print(f"Warm-up completed in {seconds:.2f}s; option ID: {raw}", flush=True)
    return {"seconds": seconds, "prediction": raw}
