# How evaluation works

A **solver** is a function that answers one multiple-choice question.
The **evaluator** runs that function on questions from a file and scores its answers:

```text
dev.jsonl -> solver(question) -> compare with correct answer -> save results
```

The file already contains the correct answers. The solver receives only `id`, `text`,
and `options`; the evaluator keeps the correct answer for scoring. The solver returns
an integer option ID or `{"prediction": 2, "trace": [...]}`. A trace is the solver's
record of its steps, such as search queries, passages, and model outputs.

## Try the included demo

From the repository root:

```bash
python evaluate.py --solver example_solver:solve --output quiz_runs/demo_v1 --limit 3
```

`example_solver:solve` means: call `solve(question)` from `example_solver.py`.
This demo always chooses the first option. It checks that evaluation works; it uses
no AI, GPU, or network. `--limit 3` means three questions.

The output directory contains:

- `answers.jsonl`: one saved record per question, including prediction, correct answer,
  trace, errors, and elapsed time.
- `summary.json`: overall/per-category accuracy and timing statistics.

Choose a new output directory each run (for example, `demo_v2`) to keep old results.

## Evaluate our actual Wikipedia agent

In `Quiz_Agent.ipynb`, run the definition cells, `load_models()` and `warm_up()` first.
Put `evaluate.py` next to the notebook, then run this cell on the GPU VM:

```python
from evaluate import evaluate as evaluate_solver

def wiki_agent(question):
    result = solve(question)
    wait_until_ready()
    return result

summary = evaluate_solver(
    wiki_agent, "dev.jsonl", "quiz_runs/wiki_agent_v1", limit=20
)
```

This uses the notebook's real model and tools. The wrapper waits for its worker to
finish between questions. Use `data/eval/dev.jsonl` when running from the repository
root instead of the VM folder. Set `limit=300` for all 300 dev questions.

## Connect another solver

For a solver in `teammate_solver.py`, use `--solver teammate_solver:solve`.
Its model should already be initialized before evaluation (in that module for CLI use).
Use the same dataset and limit for fair comparisons; questions follow file order.
The solver supplies its own JSON-serializable traces. Errors are saved and evaluation
continues. Calls over 30 seconds are counted, not cancelled. Model setup is outside
the measured time; the agent wrapper's worker wait is included. The evaluator uses
local dev data and never requests questions from the course API.

Completed answers stay saved after an interruption. To read them without a model:

```python
from evaluate import summarize
summary = summarize("quiz_runs/wiki_agent_v1/answers.jsonl")
```
