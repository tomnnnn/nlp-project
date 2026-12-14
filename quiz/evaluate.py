"""Run evaluation benchmarks over the notebook solver variants.

The public entry point is :func:`evaluate`, which mirrors the final notebook's
resumable evaluation log.  It writes one JSONL row per question and variant and
prints per-variant summaries.  A benchmark notebook can call it directly for
each dataset and variant set.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from tqdm.auto import tqdm

from quiz import config, prompts
from quiz.data import load_questions, stratified_sample, validate_questions
from quiz.lookup import prepare_variant_lookup
from quiz.solver import solve

__all__ = ["evaluate", "summarize_log"]

STAGE_FIELDS = {
    "initial": "initial_prediction",
    "wikipedia": "v9_prediction",
    "calculator": "base_prediction",
    "final": "prediction",
}


def save_event(path: str | Path, row: dict) -> None:
    with Path(path).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _stage_summary(group: list[dict]) -> dict:
    stages = {}
    for stage, field in STAGE_FIELDS.items():
        comparable = [row for row in group if row.get(field) is not None]
        correct = sum(row[field] == row["answer"] for row in comparable)
        stages[stage] = {
            "questions": len(comparable),
            "correct": correct,
            "accuracy_pct": (
                round(100 * correct / len(comparable), 2) if comparable else None
            ),
        }
    return stages


def evaluate(
    data="data/eval/dev.jsonl",
    output_path=None,
    limit=None,
    variants=("agreement",),
    *,
    allow_holdout=False,
) -> dict:
    """Evaluate one or more solver variants and return the summary.

    ``data`` may be a JSONL path or a list of question dictionaries.  The run is
    resumable: existing rows with a matching configuration hash are reused.
    """
    questions, name = load_questions(data, allow_holdout=allow_holdout)

    if isinstance(variants, str):
        variants = (variants,)
    variants = tuple(variants)
    if (
        not variants
        or set(variants) - set(config.VARIANTS)
        or len(set(variants)) != len(variants)
    ):
        raise ValueError(f"Select distinct variants from {config.VARIANTS}.")
    validate_questions(questions)
    selected = stratified_sample(
        questions, limit, seed=config.CONFIG["seed"]
    )
    by_id = {question["id"]: question for question in selected}

    public_lookup = prepare_variant_lookup(variants)
    settings = [
        questions,
        variants,
        config.CONFIG,
        prompts.ANSWER_POLICY,
        prompts.FINAL_POLICY,
        prompts.FACT_FINAL_POLICY,
        prompts.PLAN_POLICY,
        prompts.PLAN_SCHEMA,
        prompts.CALC_TOOL_POLICY,
        prompts.CALC_TOOL_SCHEMA,
        prompts.FORMULA_CHECKS,
        public_lookup["fingerprint"] if public_lookup else None,
    ]
    signature = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    output = Path(output_path or f"quiz_runs/{name}_{'-'.join(variants)}_final_clean.jsonl")
    output.parent.mkdir(parents=True, exist_ok=True)
    saved = (
        [json.loads(line) for line in output.read_bytes().splitlines() if line.strip()]
        if output.exists()
        else []
    )
    done = {(row["id"], row["variant"]): row for row in saved}
    if len(done) != len(saved) or any(
        row.get("settings_sha256") != signature
        or row["id"] not in by_id
        or row["variant"] not in variants
        for row in saved
    ):
        raise ValueError(
            "Existing log has another dataset, configuration or selection. Use a new filename."
        )

    tasks = []
    for index, question in enumerate(selected):
        shift = index % len(variants)
        for variant in variants[shift:] + variants[:shift]:
            if (question["id"], variant) not in done:
                tasks.append((question, variant))

    progress = tqdm(
        tasks,
        desc=f"{name} [{'-'.join(variants)}]",
        unit="question",
        dynamic_ncols=True,
    )
    for question, variant in progress:
        # A previous timed worker must finish before the next clock starts.
        from quiz.state import wait_until_ready

        wait_until_ready()
        result = solve(question, variant=variant)
        row = {
            **result,
            "category": question.get("category", question.get("kind", "all")),
            "answer": question["answer"],
            "correct": result["prediction"] == question["answer"],
            "settings_sha256": signature,
        }
        save_event(output, row)
        done[question["id"], variant] = row
        progress.set_postfix(
            variant=variant,
            status=row["status"],
            correct=row["correct"],
            seconds=f"{row['seconds']:.1f}s",
        )
        progress.write(
            f"{len(done)}/{len(selected) * len(variants)} | {question['id']} | "
            f"{variant} | {row['status']} | correct={row['correct']} | "
            f"{row['seconds']:.2f}s"
        )

    summary = {}
    for variant in variants:
        group = [done[question["id"], variant] for question in selected]
        times = sorted(row["seconds"] for row in group)
        base = [row for row in group if row["base_seconds"] is not None]
        summary[variant] = {
            "questions": len(group),
            "correct": sum(row["correct"] for row in group),
            "accuracy_pct": round(
                100 * sum(row["correct"] for row in group) / len(group), 2
            ),
            "initial_correct": sum(
                row["initial_prediction"] == row["answer"] for row in group
            ),
            "mean_seconds": round(sum(times) / len(times), 2),
            "p95_seconds": round(times[math.ceil(0.95 * len(times)) - 1], 2),
            "over_30s": sum(seconds > 30 for seconds in times),
            "statuses": dict(Counter(row["status"] for row in group)),
            "stages": _stage_summary(group),
            "by_category": {
                key: (
                    sum(row["category"] == key and row["correct"] for row in group),
                    sum(row["category"] == key for row in group),
                )
                for key in sorted({row["category"] for row in group})
            },
        }
        if variant == "dataset_lookup":
            summary[variant]["lookup"] = dict(
                Counter(
                    event["status"]
                    for row in group
                    for event in row["trace"]
                    if event["stage"] == "dataset_lookup"
                )
            )
        if variant == "agreement" and base:
            summary[variant].update(
                baseline_correct=sum(row["base_prediction"] == row["answer"] for row in base),
                baseline_mean_seconds=round(
                    sum(row["base_seconds"] for row in base) / len(base), 2
                ),
                fixed=sum(
                    row["correct"] and row["base_prediction"] != row["answer"]
                    for row in base
                ),
                regressed=sum(
                    not row["correct"] and row["base_prediction"] == row["answer"]
                    for row in base
                ),
                agreements=dict(Counter(row["agreement"] for row in group)),
            )
        if len(variants) > 1 and variant != variants[0]:
            reference = [done[question["id"], variants[0]] for question in selected]
            summary[variant]["vs_" + variants[0]] = {
                "fixed": sum(
                    row["correct"] and not base_row["correct"]
                    for base_row, row in zip(reference, group)
                ),
                "regressed": sum(
                    base_row["correct"] and not row["correct"]
                    for base_row, row in zip(reference, group)
                ),
            }
        print(variant, summary[variant])
    print(f"Saved: {output}")
    return summary


def summarize_log(path: str | Path) -> dict:
    """Summarize an existing evaluation JSONL without running the model."""
    rows = [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    summary = {}
    for variant in sorted({row["variant"] for row in rows}):
        group = [row for row in rows if row["variant"] == variant]
        summary[variant] = {
            "questions": len(group),
            "correct": sum(row["correct"] for row in group),
            "accuracy_pct": round(100 * sum(row["correct"] for row in group) / len(group), 2),
            "stages": _stage_summary(group),
        }
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(Path("data/eval/dev.jsonl")))
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--all", action="store_true")
    parser.add_argument(
        "--variants",
        default=config.DEFAULT_VARIANT,
        help="Comma-separated solver variants (default: agreement)",
    )
    parser.add_argument("--output", default=None)
    parser.add_argument(
        "--allow-holdout", action="store_true", help="Allow a frozen test.jsonl run"
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    variants = tuple(
        name.strip() for name in args.variants.split(",") if name.strip()
    )
    summary = evaluate(
        args.data,
        output_path=args.output,
        limit=None if args.all else args.limit,
        variants=variants,
        allow_holdout=args.allow_holdout,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
