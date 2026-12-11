"""Reusable experiment definitions shared by the CLI and the vLLM notebook.

An experiment is a solver plus the arguments that select its tools. Keeping the
definitions here means the notebook and the command line compare the same
configurations:

    python -m quiz.experiments --list
    python -m quiz.experiments --experiment agent_offline_rag --limit 20
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Sequence

import dspy

from quiz import config
from quiz.data import load_examples
from quiz.evaluate import run_evaluation
from quiz.lm import configure
from quiz.solvers import build_solver


@dataclass(frozen=True)
class Experiment:
    """A solver configuration used for an ablation or comparison."""

    solver: str
    tool_names: tuple[str, ...] | None = None
    max_iters: int | None = None
    description: str = ""


EXPERIMENTS: dict[str, Experiment] = {
    "baseline": Experiment("baseline", description="One LM call, no retrieval."),
    "rag": Experiment("rag", description="Write a query, search online Wikipedia."),
    "offline_rag": Experiment(
        "offline_rag",
        description="Write a query, search the local Simple English Wikipedia index.",
    ),
    "wikipedia": Experiment(
        "wikipedia",
        max_iters=2,
        description="Plan and repeat online Wikipedia/Wikidata searches.",
    ),
    "calculator": Experiment(
        "calculator",
        description="Calculator, equation, signed-add and formula checks.",
    ),
    "notebook": Experiment(
        "notebook",
        max_iters=2,
        description="The full final-notebook pipeline.",
    ),
    "agent_offline_rag": Experiment(
        "agent",
        tool_names=("offline_rag",),
        max_iters=config.MAX_ITERS,
        description="ReAct with only the local RAG search tool.",
    ),
    "agent_wikipedia": Experiment(
        "agent",
        tool_names=("wikipedia", "wikidata"),
        max_iters=config.MAX_ITERS,
        description="ReAct with only the online Wikipedia/Wikidata tools.",
    ),
    "agent_offline_and_wikipedia": Experiment(
        "agent",
        tool_names=("wikipedia", "wikidata", "offline_rag"),
        max_iters=config.MAX_ITERS,
        description="ReAct with both online and offline retrieval.",
    ),
    "agent_calculator": Experiment(
        "agent",
        tool_names=("calculator", "check_equation", "signed_add"),
        max_iters=config.MAX_ITERS,
        description="ReAct with calculation tools, for calculator-efficiency runs.",
    ),
}


def solver_kwargs(experiment: Experiment) -> dict[str, Any]:
    """Translate an experiment into ``build_solver`` keyword arguments."""
    kwargs: dict[str, Any] = {}
    if experiment.solver == "agent":
        if experiment.tool_names is not None:
            kwargs["tool_names"] = list(experiment.tool_names)
        if experiment.max_iters is not None:
            kwargs["max_iters"] = experiment.max_iters
    elif experiment.solver == "wikipedia" and experiment.max_iters is not None:
        kwargs["max_searches"] = experiment.max_iters
    elif experiment.solver == "notebook" and experiment.max_iters is not None:
        kwargs["max_tool_calls"] = experiment.max_iters
    return kwargs


def build_experiment_solver(
    name: str,
    *,
    overrides: dict[str, Any] | None = None,
    max_iters: int | None = None,
) -> tuple[dspy.Module, Experiment]:
    """Build the solver for a named experiment."""
    try:
        experiment = EXPERIMENTS[name]
    except KeyError:
        raise ValueError(
            f"Unknown experiment {name!r}; choose from {', '.join(EXPERIMENTS)}"
        ) from None
    if max_iters is not None and experiment.solver in {"agent", "wikipedia", "notebook"}:
        experiment = replace(experiment, max_iters=max_iters)
    kwargs = solver_kwargs(experiment)
    kwargs.update(overrides or {})
    return build_solver(experiment.solver, **kwargs), experiment


def run_experiment(
    name: str,
    examples: Sequence[dspy.Example],
    *,
    data: str = "",
    model: str | None = None,
    threads: int = 1,
    display_table: bool = False,
    output: str | Path | None = None,
    mlflow_experiment: str | None = None,
    mlflow_run_name: str | None = None,
    no_mlflow: bool = False,
    overrides: dict[str, Any] | None = None,
    max_iters: int | None = None,
):
    """Build and evaluate one named experiment; returns ``run_evaluation``'s tuple."""
    solver, experiment = build_experiment_solver(
        name, overrides=overrides, max_iters=max_iters
    )
    return run_evaluation(
        solver,
        examples,
        solver_name=name,
        data=data,
        model=model,
        threads=threads,
        display_table=display_table,
        output=output,
        max_iters=experiment.max_iters,
        mlflow_experiment=mlflow_experiment,
        mlflow_run_name=mlflow_run_name,
        no_mlflow=no_mlflow,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=sorted(EXPERIMENTS), default=None)
    parser.add_argument("--list", action="store_true", help="List the experiments and exit")
    parser.add_argument("--data", default=str(config.DATA_DIR / "dev.jsonl"))
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--model", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--table", action="store_true")
    parser.add_argument("--experiment-name", default=None, help="MLflow experiment name")
    parser.add_argument("--no-mlflow", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.list or not args.experiment:
        for name, experiment in EXPERIMENTS.items():
            print(f"{name:30s} {experiment.solver:12s} {experiment.description}")
        if not args.experiment:
            return

    examples = load_examples(args.data, limit=None if args.all else args.limit)
    configure(model=args.model)
    _, summary, output = run_experiment(
        args.experiment,
        examples,
        data=args.data,
        model=args.model or config.MODEL,
        threads=args.threads,
        display_table=args.table,
        output=args.output,
        mlflow_experiment=args.experiment_name,
        no_mlflow=args.no_mlflow,
    )
    print(json.dumps(summary, indent=2))
    print(f"Saved: {output.resolve()}")


if __name__ == "__main__":
    main()
