"""Evaluate a solver with ``dspy.Evaluate`` and log the run with MLflow.

Examples:
    python -m quiz.evaluate --solver baseline --limit 20
    python -m quiz.evaluate --solver rag --limit 50 --threads 4 --table
    python -m quiz.evaluate --solver agent --all --no-mlflow

Results are written to ``metrics/<solver>_<timestamp>.json``.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import dspy
import mlflow

from quiz import config
from quiz.data import load_examples
from quiz.lm import configure
from quiz.metrics import answer_accuracy, coerce_option
from quiz.solvers import SOLVERS, build_solver

logger = logging.getLogger(__name__)


class _GuardedSolver(dspy.Module):
    """Turn a solver exception into an invalid prediction, scored as ``0``."""

    def __init__(self, solver: dspy.Module):
        super().__init__()
        self.solver = solver

    def __call__(self, **kwargs: Any) -> dspy.Prediction:
        try:
            return self.solver(**kwargs)
        except Exception as error:
            logger.warning("Solver failed: %s: %s", type(error).__name__, error)
            return dspy.Prediction(
                answer=None, error=f"{type(error).__name__}: {error}"
            )


def setup_mlflow(
    experiment: str | None = None,
    *,
    tracking_uri: str | None = None,
) -> None:
    """Use a local SQLite store by default and enable DSPy autologging."""
    mlflow.set_tracking_uri(tracking_uri or config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(experiment or config.MLFLOW_EXPERIMENT)
    try:
        mlflow.dspy.autolog(log_traces=True, log_evals=True)
    except TypeError:  # older MLflow releases
        mlflow.dspy.autolog()


def _serializable(value: Any) -> Any:
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        return str(value)


def _prediction_data(prediction: dspy.Prediction) -> dict:
    try:
        items = prediction.items()
    except AttributeError:
        return {}
    return {key: _serializable(value) for key, value in items}


def _row(example: dspy.Example, prediction: dspy.Prediction, score: float) -> dict:
    return {
        "id": example.id,
        "category": example.category,
        "question": example.question,
        "answer": int(example.answer),
        "prediction": coerce_option(
            getattr(prediction, "answer", None), example.option_ids
        ),
        "raw_prediction": _serializable(getattr(prediction, "answer", None)),
        "score": float(score),
        "prediction_data": _prediction_data(prediction),
    }


def _summary(rows: list[dict], solver_name: str, data: str, model: str) -> dict:
    by_category: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_category[row["category"]].append(row)

    def group_metrics(group: list[dict]) -> dict:
        correct = sum(row["score"] for row in group)
        return {
            "questions": len(group),
            "correct": int(correct),
            "accuracy": correct / len(group) if group else 0.0,
        }

    correct = sum(row["score"] for row in rows)
    return {
        "solver": solver_name,
        "model": model,
        "data": data,
        "questions": len(rows),
        "correct": int(correct),
        "accuracy": correct / len(rows) if rows else 0.0,
        "by_category": {
            category: group_metrics(group)
            for category, group in sorted(by_category.items())
        },
    }


def evaluate(
    solver: dspy.Module,
    examples: list[dspy.Example],
    *,
    solver_name: str = "solver",
    data: str = "",
    model: str | None = None,
    threads: int = 1,
    display_table: bool = False,
    output: str | Path | None = None,
) -> tuple[dspy.evaluate.EvaluationResult, dict, Path]:
    """Run ``dspy.Evaluate`` and save the per-question results and summary."""
    evaluator = dspy.Evaluate(
        devset=examples,
        metric=answer_accuracy,
        num_threads=threads,
        display_progress=True,
        display_table=display_table,
        max_errors=len(examples),
    )
    started = time.perf_counter()
    result = evaluator(_GuardedSolver(solver))
    elapsed = time.perf_counter() - started

    rows = [_row(example, prediction, score) for example, prediction, score in result.results]
    summary = _summary(rows, solver_name, data, model or config.MODEL)
    summary["seconds"] = elapsed
    summary["seconds_per_question"] = elapsed / len(rows) if rows else 0.0
    summary["questions_per_second"] = len(rows) / elapsed if elapsed else 0.0

    if output is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output = config.METRICS_DIR / f"{solver_name}_{stamp}.json"
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return result, summary, output


def run_evaluation(
    solver: dspy.Module,
    examples: list[dspy.Example],
    *,
    solver_name: str = "solver",
    data: str = "",
    model: str | None = None,
    threads: int = 1,
    display_table: bool = False,
    output: str | Path | None = None,
    max_iters: int | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    disable_thinking: bool | None = None,
    mlflow_experiment: str | None = None,
    mlflow_tracking_uri: str | None = None,
    mlflow_run_name: str | None = None,
    no_mlflow: bool = False,
) -> tuple[dspy.evaluate.EvaluationResult, dict, Path]:
    """Run one evaluation and optionally log it to MLflow.

    This is the reusable version of the CLI path: pass an already-built solver
    and examples from Python or a notebook.
    """
    if no_mlflow:
        return evaluate(
            solver,
            examples,
            solver_name=solver_name,
            data=data,
            model=model,
            threads=threads,
            display_table=display_table,
            output=output,
        )

    setup_mlflow(mlflow_experiment, tracking_uri=mlflow_tracking_uri)
    thinking = config.DISABLE_THINKING if disable_thinking is None else disable_thinking
    params = {
        "solver": solver_name,
        "model": model or config.MODEL,
        "data": data,
        "questions": len(examples),
        "threads": threads,
        "temperature": config.TEMPERATURE if temperature is None else temperature,
        "max_tokens": config.MAX_TOKENS if max_tokens is None else max_tokens,
        "disable_thinking": "1" if thinking else "0",
    }
    if max_iters is not None:
        params["max_iters"] = max_iters

    with mlflow.start_run(run_name=mlflow_run_name or solver_name):
        mlflow.log_params(params)
        result, summary, metrics_path = evaluate(
            solver,
            examples,
            solver_name=solver_name,
            data=data,
            model=model,
            threads=threads,
            display_table=display_table,
            output=output,
        )
        mlflow.log_metric("accuracy", summary["accuracy"])
        mlflow.log_metric("seconds", summary["seconds"])
        mlflow.log_metric("seconds_per_question", summary["seconds_per_question"])
        mlflow.log_metric("questions_per_second", summary["questions_per_second"])
        for category, group in summary["by_category"].items():
            key = re.sub(r"[^0-9A-Za-z_]", "_", category)
            mlflow.log_metric(f"accuracy_{key}", group["accuracy"])
            mlflow.log_metric(f"questions_{key}", group["questions"])
        mlflow.set_tags({
            "categories": ",".join(summary["by_category"]),
            "solver": solver_name,
            "model": model or config.MODEL,
        })
        mlflow.log_dict(summary, "summary.json")
        mlflow.log_dict({"by_category": summary["by_category"]}, "by_category.json")
        mlflow.log_artifact(str(metrics_path))

    return result, summary, metrics_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", choices=sorted(SOLVERS), default="baseline")
    parser.add_argument("--data", default=str(config.DATA_DIR / "dev.jsonl"))
    parser.add_argument("--limit", type=int, default=20, help="Questions to evaluate (default: 20)")
    parser.add_argument("--all", action="store_true", help="Evaluate every question")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--model", default=None, help="Override QUIZ_MODEL (LiteLLM string)")
    parser.add_argument(
        "--tools",
        default=None,
        help="Comma-separated tools for the agent, e.g. offline_rag or wikipedia,wikidata",
    )
    parser.add_argument(
        "--offline-method",
        choices=["bm25", "dense", "hybrid"],
        default=None,
        help="Override QUIZ_OFFLINE_RETRIEVER for offline_rag and the offline tool",
    )
    parser.add_argument("--offline-index", default=None, help="BM25 index folder override")
    parser.add_argument("--offline-dense-index", default=None, help="Dense index folder override")
    parser.add_argument("--max-iters", type=int, default=None, help="Agent tool turns / search rounds (default: 6 for agent, 2 for search solvers)")
    parser.add_argument("--output", default=None, help="Output JSON (default: metrics/<solver>_<time>.json)")
    parser.add_argument("--table", action="store_true", help="Display dspy's result table")
    parser.add_argument("--experiment", default=None, help="MLflow experiment name")
    parser.add_argument("--run-name", default=None, help="MLflow run name")
    parser.add_argument("--no-mlflow", action="store_true", help="Skip MLflow logging")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    examples = load_examples(args.data, limit=None if args.all else args.limit)
    configure(model=args.model)

    offline_retriever = None
    if args.offline_method or args.offline_index or args.offline_dense_index:
        from quiz.rag.offline import load_retriever

        offline_retriever = load_retriever(
            args.offline_method,
            bm25_index=args.offline_index,
            dense_index=args.offline_dense_index,
        )

    kwargs: dict[str, Any]
    if args.solver == "agent":
        max_iters = args.max_iters if args.max_iters is not None else config.MAX_ITERS
        kwargs = {"max_iters": max_iters}
        if args.tools:
            kwargs["tool_names"] = [
                name.strip() for name in args.tools.split(",") if name.strip()
            ]
        if offline_retriever is not None:
            kwargs["offline_retriever"] = offline_retriever
    elif args.solver == "offline_rag":
        max_iters = None
        kwargs = (
            {"retriever": offline_retriever}
            if offline_retriever is not None
            else {}
        )
    elif args.solver == "wikipedia":
        max_iters = args.max_iters if args.max_iters is not None else 2
        kwargs = {"max_searches": max_iters}
    elif args.solver == "notebook":
        max_iters = args.max_iters if args.max_iters is not None else 2
        kwargs = {"max_tool_calls": max_iters}
    else:
        max_iters = None
        kwargs = {}
    solver = build_solver(args.solver, **kwargs)

    _, summary, output = run_evaluation(
        solver,
        examples,
        solver_name=args.solver,
        data=args.data,
        model=args.model or config.MODEL,
        threads=args.threads,
        display_table=args.table,
        output=args.output,
        max_iters=max_iters,
        mlflow_experiment=args.experiment,
        mlflow_run_name=args.run_name,
        no_mlflow=args.no_mlflow,
    )

    print(json.dumps(summary, indent=2))
    print(f"Saved: {output.resolve()}")


if __name__ == "__main__":
    main()
