"""Evaluate a synchronous solver on labeled JSONL questions. Standard library only."""

import argparse
import copy
import importlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path


def _metrics(rows):
    if not rows:
        return {"questions": 0}
    times = sorted(row["seconds"] for row in rows)
    correct = sum(row["correct"] for row in rows)
    return {
        "questions": len(rows),
        "correct": correct,
        "accuracy_pct": 100 * correct / len(rows),
        "invalid": sum(row["invalid"] for row in rows),
        "errors": sum(row["error"] is not None for row in rows),
        "mean_seconds": sum(times) / len(times),
        "p95_seconds": times[math.ceil(.95 * len(times)) - 1],
        "max_seconds": max(times),
        "over_30s": sum(seconds > 30 for seconds in times),
    }


def summarize(results_path):
    """Read saved answers and return overall/per-category metrics; no solver calls."""
    rows = [json.loads(line) for line in Path(results_path).read_text(encoding="utf-8").splitlines()
            if line.strip()]
    categories = defaultdict(list)
    for row in rows:
        categories[row["category"]].append(row)
    return {
        "solver": rows[0]["solver"] if rows else None,
        "overall": _metrics(rows),
        "by_category": {category: _metrics(group) for category, group in sorted(categories.items())},
    }


def evaluate(solver, data_path, output_dir, limit=20, name=None):
    """solver(question) returns an integer option ID or a JSON-serializable result dict.

    A result dict needs prediction and may include trace plus other fields. Model setup
    belongs before this call. Questions are evaluated sequentially in dataset order.
    """
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive, or None for all questions")
    questions = [json.loads(line) for line in Path(data_path).read_text(encoding="utf-8").splitlines()
                 if line.strip()][:limit]
    if not questions:
        raise ValueError("No questions selected")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    answers_path = output_dir / "answers.jsonl"
    name = name or getattr(solver, "__name__", type(solver).__name__)
    print(f"Results: {answers_path.resolve()}", flush=True)
    with answers_path.open("w", encoding="utf-8") as handle:
        for number, question in enumerate(questions, 1):
            public = {key: copy.deepcopy(question[key]) for key in ("id", "text", "options")}
            started = time.perf_counter()
            try:
                result = solver(copy.deepcopy(public))
                seconds = time.perf_counter() - started
                if not isinstance(result, dict):
                    result = {"prediction": result}
                json.dumps(result)  # Traces must be JSON-serializable.
                error = result.get("error")
                if error is None and result.get("status") == "error":
                    error = "Solver reported status=error; see trace"
            except Exception as exc:
                seconds = time.perf_counter() - started
                result = {"prediction": None}
                error = f"{type(exc).__name__}: {exc}"
            prediction = result.get("prediction")
            valid = type(prediction) is int and prediction in {o["id"] for o in public["options"]}
            row = {
                "solver": name, "id": question["id"], "category": question.get("category") or "unknown",
                "question": public, "prediction": prediction, "answer": question["answer"],
                "correct": valid and prediction == question["answer"], "invalid": not valid,
                "seconds": seconds, "error": error, "trace": result.get("trace", []),
                "details": {k: v for k, v in result.items() if k not in {"prediction", "trace", "error"}},
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            print(f"{number}/{len(questions)} | {question['id']} | "
                  f"correct={row['correct']} | {seconds:.2f}s", flush=True)
    summary = summarize(answers_path)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", required=True, help="Python file:function, e.g. example_solver:solve")
    parser.add_argument("--data", default="data/eval/dev.jsonl")
    parser.add_argument("--output", required=True, help="New run directory")
    parser.add_argument("--limit", type=int, default=20, help="Question count (default: 20)")
    args = parser.parse_args()
    if ":" not in args.solver:
        parser.error("--solver must be module:function")
    # Check the destination before importing a module that might load a model.
    if Path(args.output).exists():
        parser.error("Output directory already exists; choose a new run name")
    module, function = args.solver.split(":", 1)
    try:
        solver = getattr(importlib.import_module(module), function)
    except ModuleNotFoundError as exc:
        if exc.name != module:
            raise
        parser.error(
            f"Solver module '{module}' was not found. '{module}:{function}' means "
            f"function '{function}' in '{module}.py'. "
            "Try --solver example_solver:solve for the included demo (no model needed).")
    evaluate(solver, args.data, args.output, limit=args.limit, name=args.solver)


if __name__ == "__main__":
    main()
