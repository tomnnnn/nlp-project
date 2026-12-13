# How evaluation works

A **solver** is a DSPy module that answers one multiple-choice question. Evaluation
uses `dspy.Evaluate`:

```text
dev.jsonl -> dspy.Example -> solver(question=...) -> metric -> metrics/<run>.json
```

## Data

`quiz/data.py` reads a labelled JSONL file. Each row contains `id`, `category`,
`text`, `options` (`[{"id", "text"}]`) and the correct `answer`. Only the formatted
question is passed to the solver; `answer` and `option_ids` stay on the example as
labels.

`--limit N` does not simply take the first N rows, because the files are grouped by
category. It round-robins across categories so a small run still covers the quiz.

## Metric

The metric is `quiz.metrics.answer_accuracy`. It returns `1.0` only when the
prediction is a valid option ID and equals the answer key. Invalid text, out-of-range
IDs and exceptions score `0.0`. `quiz/evaluate.py` wraps the solver so an exception
becomes an invalid prediction, so one broken question does not abort the whole run.

## Running

```bash
python -m quiz.evaluate --solver baseline --limit 20
python -m quiz.evaluate --solver rag --limit 50 --threads 4 --table
python -m quiz.evaluate --solver offline_rag --limit 20
python -m quiz.evaluate --solver wikipedia --limit 20
python -m quiz.evaluate --solver calculator --limit 20
python -m quiz.evaluate --solver agreement --limit 20
python -m quiz.evaluate --solver notebook --all --no-mlflow
python -m quiz.evaluate --solver agent --all --no-mlflow
python -m quiz.evaluate --solver agent --tools offline_rag --all --no-mlflow
python -m quiz.evaluate --solver agent --tools wikipedia,wikidata,offline_rag --all
```

`--solver` is one of `baseline`, `rag`, `offline_rag`, `wikipedia`, `calculator`,
`agreement`, `agent` or `notebook` (see `quiz/solvers/__init__.py`).
`offline_rag` uses the local corpus from `quiz/rag/offline/`; build it with
`scripts/build_corpus.py` and `scripts/build_index.py` first. `--tools` restricts
the agent to a comma-separated subset of `wikipedia`, `wikidata`, `calculator`,
`check_equation`, `signed_add` and `offline_rag`. The offline path can be
overridden with `--offline-method bm25|dense|hybrid`, `--offline-index` and
`--offline-dense-index`.

The search/calculator/agreement solvers mirror the final notebook: repeated
Wikipedia search, calculator refinement, rotated-option agreement, and the full
pipeline. `--max-iters` controls tool turns or search rounds for `agent`,
`wikipedia` and `notebook`. `--threads` controls `dspy.Evaluate`'s worker count.
The default is 1, which is the safest choice for a single local vLLM instance.

For Qwen3/Qwen3.5 on vLLM, set `QUIZ_DISABLE_THINKING=1`. Without it, the model's
thinking block can end with a bare `</think>` that DSPy's ReAct XML parser rejects.
The default `QUIZ_MAX_TOKENS` is `2048`, enough for one ReAct thought plus its
tool call. If the log reports a truncated LM response, raise it and the server's
context length. The `agent` solver also falls back to a direct answer if a ReAct
turn fails.

`vllm_evaluate.ipynb` does not use these environment variables. Its first cell
sets both model IDs, `API_BASE`, `TEMPERATURE`, `MAX_TOKENS`,
`DISABLE_THINKING` and the retrieval settings explicitly; each experiment cell
then sets its own solver and tool subset. The notebook also has one section per
model (Qwen3.5 2B and 9B). Each section runs every individual solver plus the
agent tool ablations and reports accuracy and wall-clock speed in one table,
then stops the server it started. The final section compares the two models.

### Agent tool subsets from Python

```python
from quiz.data import load_examples
from quiz.evaluate import run_evaluation
from quiz.lm import configure
from quiz.solvers import build_solver

configure()
examples = load_examples("data/eval/dev.jsonl", limit=20)

solver = build_solver(
    "agent",
    tool_names=["wikipedia", "wikidata", "offline_rag"],
    max_iters=6,
)
result, summary, path = run_evaluation(
    solver,
    examples,
    solver_name="agent_retrieval_tools",
    data="data/eval/dev.jsonl",
    max_iters=6,
    no_mlflow=True,
)
```

### From Python

The CLI is only a thin wrapper. Import and call the same functions directly:

```python
from quiz.data import load_examples
from quiz.evaluate import run_evaluation
from quiz.lm import configure
from quiz.solvers import build_solver

configure()  # reads QUIZ_MODEL / QUIZ_API_BASE / QUIZ_API_KEY
examples = load_examples("data/eval/dev.jsonl", limit=20)
solver = build_solver("rag")

result, summary, metrics_path = run_evaluation(
    solver,
    examples,
    solver_name="rag",
    data="data/eval/dev.jsonl",
    threads=1,
    no_mlflow=True,  # omit to log to MLflow
)
print(summary["accuracy"], metrics_path)
```

`run_evaluation` wraps `dspy.Evaluate`, writes the metrics JSON and handles MLflow.
Use `evaluate` if you want the same run without MLflow, or build the
`dspy.Evaluate` object yourself when you need custom behaviour. For the agent,
pass `build_solver("agent", max_iters=6)` and
`max_iters=6` to `run_evaluation` so the parameter is logged with the run.

## Output

Every run writes one JSON file to `metrics/`:

```json
{
  "summary": {
    "solver": "rag",
    "model": "openai/Qwen/Qwen3.5-9B",
    "questions": 20,
    "correct": 13,
    "accuracy": 0.65,
    "seconds": 84.2,
    "seconds_per_question": 4.21,
    "questions_per_second": 0.238,
    "by_category": {"ancient_history": {"questions": 4, "correct": 3, "accuracy": 0.75}}
  },
  "rows": [
    {
      "id": "...",
      "category": "ancient_history",
      "answer": 2,
      "prediction": 2,
      "score": 1.0,
      "prediction_data": {"rationale": "...", "answer": 2}
    }
  ]
}
```

`prediction_data` keeps the solver's reasoning and ReAct trajectory when the module
returns them.

## MLflow

MLflow logging is on by default. The store is a local SQLite database
(`mlflow.db`) unless `MLFLOW_TRACKING_URI` is set, and the experiment is `quiz`
unless `MLFLOW_EXPERIMENT` is set. `mlflow.dspy.autolog` records DSPy traces and
evaluation events, while the runner logs the accuracy, wall-clock timing
(`seconds`, `seconds_per_question`, `questions_per_second`), parameters and the
metrics JSON as an artifact.

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Use `--no-mlflow` for a run without an MLflow store.
