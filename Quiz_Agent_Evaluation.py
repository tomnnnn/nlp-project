# %% [markdown]
# # Quiz Agent Evaluation

# %%
import sys
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Callable

SRC = Path.cwd() / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from IPython.display import display

from agent import solve, wait_until_ready, warm_up
from config import CONFIG
from evaluation import (
    VARIANTS,
    category_accuracy_table,
    combination_table,
    disjointness_summary_table,
    disjointness_table,
    flip_overlap_tables,
    flips_detail_table,
    load_offline_retriever,
    load_questions,
    plot_accuracy,
    plot_category_accuracy,
    plot_flip_overlaps,
    plot_flip_uniqueness,
    plot_wins_losses,
    read_records,
    run_variant,
    safe_name,
    solver_summary_table,
    solve_baseline,
    summary_table,
    variant_complete,
    variant_path,
)
from models import is_loaded, load_models, unload_models

MODEL_IDS = {
    "Qwen3.5-2B": "Qwen/Qwen3.5-2B",
    "Qwen3.5-9B": "Qwen/Qwen3.5-9B",
}
DATA_PATH = Path("data/eval/test.jsonl")
LIMIT = None
BM25_INDEX_PATH = Path("data/index/bm25_simplewiki")
DENSE_INDEX_PATH = Path("data/index/dense_simplewiki")
OUTPUT_DIR = Path("data/eval_runs/quiz_agent_evaluation")
BUDGET_SECONDS = CONFIG["budget_seconds"]
RESUME = True
ALLOW_MODEL_DOWNLOAD = False

# %%
questions = load_questions(DATA_PATH, limit=LIMIT)
print(f"Evaluating {len(questions)} questions from {DATA_PATH}")

# %% [markdown]
# ## Evaluation helper

# %%
@dataclass(frozen=True)
class Solver:
    key: str
    label: str
    solve: Callable[[dict], dict]


def evaluate_solver(solver, model_specs, questions, *, output_dir,
                    allow_download=False, resume=True, progress=print):
    """Evaluate one Solver on every requested model, caching results per model/setup."""
    if not isinstance(solver, Solver):
        raise TypeError("Pass a Solver(key, label, solve).")
    if solver.key not in VARIANTS:
        raise ValueError(f"Unknown variant: {solver.key}")
    output_dir = Path(output_dir)
    question_ids = [q["id"] for q in questions]
    all_records = []
    for model_label, model_id in model_specs.items():
        path = variant_path(output_dir / safe_name(model_label), solver.key)
        if resume and variant_complete(path, model_label, model_id, solver.key, question_ids):
            if progress is not None:
                progress(f"Using cached results for {model_label} / {solver.key}")
            rows = {row["question_id"]: row for row in read_records(path)}
            all_records.extend(rows[qid] for qid in question_ids)
            continue
        if is_loaded():
            unload_models()
        wait_until_ready()
        if progress is not None:
            progress(f"Loading {model_label} ({model_id})")
        try:
            load_models(allow_download=allow_download, model_id=model_id)
            warm_up()
            records = run_variant(
                model_label, model_id, solver, questions, path,
                resume=resume, progress=progress,
            )
            all_records.extend(records)
        finally:
            wait_until_ready()
            unload_models()
        if progress is not None:
            progress(f"Unloaded {model_label}")
    return all_records

# %% [markdown]
# ## Baseline

# %%
baseline = Solver(
    key="baseline",
    label="Baseline",
    solve=partial(solve_baseline, budget_seconds=BUDGET_SECONDS),
)
baseline_records = evaluate_solver(
    baseline,
    MODEL_IDS,
    questions,
    output_dir=OUTPUT_DIR,
    allow_download=ALLOW_MODEL_DOWNLOAD,
    resume=RESUME,
)
display(solver_summary_table(baseline_records))

# %% [markdown]
# ## Wikipedia live only

# %%
wikipedia_live = Solver(
    key="wikipedia_live",
    label="Wikipedia live only",
    solve=partial(solve, budget_seconds=BUDGET_SECONDS, tools=("wikipedia",)),
)
wikipedia_live_records = evaluate_solver(
    wikipedia_live,
    MODEL_IDS,
    questions,
    output_dir=OUTPUT_DIR,
    allow_download=ALLOW_MODEL_DOWNLOAD,
    resume=RESUME,
)
display(solver_summary_table(wikipedia_live_records))

# %% [markdown]
# ## Wikipedia offline: BM25 only

# %%
bm25_retriever = load_offline_retriever("bm25", BM25_INDEX_PATH, DENSE_INDEX_PATH)
wikipedia_offline_bm25 = Solver(
    key="wikipedia_offline_bm25",
    label="Wikipedia offline (BM25 only)",
    solve=partial(
        solve,
        budget_seconds=BUDGET_SECONDS,
        tools=("wikipedia",),
        offline_retriever=bm25_retriever,
    ),
)
wikipedia_offline_bm25_records = evaluate_solver(
    wikipedia_offline_bm25,
    MODEL_IDS,
    questions,
    output_dir=OUTPUT_DIR,
    allow_download=ALLOW_MODEL_DOWNLOAD,
    resume=RESUME,
)
display(solver_summary_table(wikipedia_offline_bm25_records))

# %% [markdown]
# ## Wikipedia offline: dense only

# %%
dense_retriever = load_offline_retriever("dense", BM25_INDEX_PATH, DENSE_INDEX_PATH)
wikipedia_offline_dense = Solver(
    key="wikipedia_offline_dense",
    label="Wikipedia offline (dense only)",
    solve=partial(
        solve,
        budget_seconds=BUDGET_SECONDS,
        tools=("wikipedia",),
        offline_retriever=dense_retriever,
    ),
)
wikipedia_offline_dense_records = evaluate_solver(
    wikipedia_offline_dense,
    MODEL_IDS,
    questions,
    output_dir=OUTPUT_DIR,
    allow_download=ALLOW_MODEL_DOWNLOAD,
    resume=RESUME,
)
display(solver_summary_table(wikipedia_offline_dense_records))

# %% [markdown]
# ## Wikipedia offline: hybrid (BM25 + dense)

# %%
hybrid_retriever = load_offline_retriever("hybrid", BM25_INDEX_PATH, DENSE_INDEX_PATH)
wikipedia_offline_hybrid = Solver(
    key="wikipedia_offline_hybrid",
    label="Wikipedia offline (hybrid)",
    solve=partial(
        solve,
        budget_seconds=BUDGET_SECONDS,
        tools=("wikipedia",),
        offline_retriever=hybrid_retriever,
    ),
)
wikipedia_offline_hybrid_records = evaluate_solver(
    wikipedia_offline_hybrid,
    MODEL_IDS,
    questions,
    output_dir=OUTPUT_DIR,
    allow_download=ALLOW_MODEL_DOWNLOAD,
    resume=RESUME,
)
display(solver_summary_table(wikipedia_offline_hybrid_records))

# %% [markdown]
# ## Calculator only

# %%
calculator = Solver(
    key="calculator",
    label="Calculator only",
    solve=partial(solve, budget_seconds=BUDGET_SECONDS, tools=("calculator",)),
)
calculator_records = evaluate_solver(
    calculator,
    MODEL_IDS,
    questions,
    output_dir=OUTPUT_DIR,
    allow_download=ALLOW_MODEL_DOWNLOAD,
    resume=RESUME,
)
display(solver_summary_table(calculator_records))

# %% [markdown]
# ## Agent: live Wikipedia + calculator

# %%
agent = Solver(
    key="agent",
    label="Agent (Wiki live + Calculator)",
    solve=partial(
        solve,
        budget_seconds=BUDGET_SECONDS,
        tools=("wikipedia", "calculator"),
    ),
)
agent_records = evaluate_solver(
    agent,
    MODEL_IDS,
    questions,
    output_dir=OUTPUT_DIR,
    allow_download=ALLOW_MODEL_DOWNLOAD,
    resume=RESUME,
)
display(solver_summary_table(agent_records))

# %% [markdown]
# ## Combined comparison

# %%
records = [
    *baseline_records,
    *wikipedia_live_records,
    *wikipedia_offline_bm25_records,
    *wikipedia_offline_dense_records,
    *wikipedia_offline_hybrid_records,
    *calculator_records,
    *agent_records,
]
summary = summary_table(records)
display(summary)

# %% [markdown]
# ## Flip overlap and disjointness

# %%
display(disjointness_table(records))
display(disjointness_summary_table(records))

for model, matrix in flip_overlap_tables(records).items():
    print(model)
    display(matrix)

display(combination_table(records))

# %% [markdown]
# ## Wrong-to-right questions

# %%
display(flips_detail_table(records))

# %% [markdown]
# ## Accuracy by category

# %%
display(category_accuracy_table(records))

# %% [markdown]
# ## Plots

# %%
import matplotlib.pyplot as plt

for fig in [
    plot_accuracy(summary),
    plot_wins_losses(summary),
    plot_flip_uniqueness(records),
    plot_flip_overlaps(records),
    plot_category_accuracy(records),
]:
    if fig is not None:
        display(fig)
        plt.close(fig)
