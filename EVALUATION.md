# Shared evaluation

`evaluate.py` runs any synchronous `solver(question)` on labeled JSONL data.
The solver receives only `id`, `text`, and `options`. Return an integer option ID,
or `{"prediction": 2, "trace": [...]}`. Each solver supplies its own JSON-serializable
trace (prompts, tool calls, passages, outputs); extra result fields are also saved.

From Python or a notebook, after loading your model:

```python
from evaluate import evaluate as evaluate_solver

summary = evaluate_solver(
    my_solver, "data/eval/dev.jsonl", "quiz_runs/my_solver_v1", limit=20
)
```

For `Quiz_Agent.ipynb`, run its definition cells, `load_models()` and `warm_up()` first.
Use this adapter so its background worker finishes before the next question:

```python
def my_solver(question):
    result = solve(question)
    wait_until_ready()
    return result
```

From the repository root, a solver defined in `my_solver.py` as `solve(question)`
can also be selected by name (its model must be initialized by that module):

```bash
python evaluate.py --solver my_solver:solve --data data/eval/dev.jsonl --output quiz_runs/my_solver_v1 --limit 20
```

Use the same dataset and limit for each solver; questions follow file order.
Set `limit=300` / `--limit 300` for the full dev set. On the VM, use `dev.jsonl`
if that file is next to the notebook. Choose a new output directory for each run.

`answers.jsonl` saves each answer, trace, correctness, error, and elapsed time immediately.
`summary.json` contains overall/per-category accuracy, invalid/error counts, mean/p95/max
time, and counts over 30 seconds. Errors count as questions and evaluation continues.
The evaluator reports overruns; it does not cancel calls. Timings exclude model setup
but include the adapter's worker drain. The course API is never called by the evaluator.

After an interruption, completed rows remain readable without a model or GPU:

```python
from evaluate import summarize
summary = summarize("quiz_runs/my_solver_v1/answers.jsonl")
```
