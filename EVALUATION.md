# How evaluation works

The benchmark works on the same pipeline the live agent uses:

```text
dev.jsonl -> quiz.data -> quiz.solver.solve -> quiz.evaluate -> quiz_runs/*.jsonl
```

`Quiz_Agent_Evaluation.ipynb` is the benchmark and report. It loads the model once,
runs every selected solver variant, and displays the comparison tables.

## Data

A labelled JSONL row contains `id`, `category`, `text`, `options`
(`[{"id", "text"}]`) and the correct `answer` (an option ID). The solver receives only
`id`, `text` and `options`.

`quiz.data.load_questions` also treats `test.jsonl` as a frozen holdout: evaluating it
requires an explicit `allow_holdout=True` / `--allow-holdout`.

`LIMIT` / `--limit` takes a deterministic category-balanced sample instead of the first
N rows, so a small run still covers every category.

## Solver variants

`quiz.config.VARIANTS` defines the versions compared by the benchmark:

| Variant | Stops after |
| --- | --- |
| `baseline` | the initial direct answer |
| `wikipedia` | planned Wikipedia/Wikidata search |
| `calculator` | calculator/formula refinement |
| `agreement` | rotated-option agreement (the complete pipeline) |
| `dataset_lookup` | public lookup with a full-pipeline fallback |

The worker also records `initial_prediction`, `v9_prediction`,
`base_prediction` and the final `prediction`. The `agreement` run therefore reports
all four stages without rerunning the pipeline for each stage.

## Metric

The primary metric is exact option-ID accuracy: a prediction is correct only when it
equals the labelled `answer`. Invalid predictions, errors and deadline expiries count
as wrong. Statuses are reported separately so model failures are not hidden.

For each variant the summary contains:

- `questions`, `correct`, `accuracy_pct`;
- `mean_seconds`, `p95_seconds`, `over_30s`;
- `statuses` (`complete`, `deadline`, `error`);
- `stages` (`initial`, `wikipedia`, `calculator`, `final`);
- `by_category` (`[correct, questions]` per category);
- for `agreement`: `fixed`, `regressed`, `baseline_correct`, `agreements`;
- for `dataset_lookup`: hit/miss/ambiguous counts.

## Running

The notebook is the recommended entry point:

```bash
pip install -e ".[model,eval]"
jupyter lab Quiz_Agent_Evaluation.ipynb
```

Set `MODEL_ID`, `DATASETS`, `LIMIT` and `EVAL_VARIANTS` in the configuration cell.
`dataset_lookup` is skipped automatically when `public_mmlu_arc.jsonl.gz` is missing.

From Python:

```python
from quiz.evaluate import evaluate

summary = evaluate(
    "data/eval/dev.jsonl",
    output_path="quiz_runs/dev_all.jsonl",
    limit=20,
    variants=("baseline", "wikipedia", "calculator", "agreement"),
)
```

From the CLI:

```bash
python -m quiz.evaluate --data data/eval/dev.jsonl --limit 20 \
    --variants baseline,wikipedia,calculator,agreement
python -m quiz.evaluate --data data/eval/dev.jsonl --all \
    --variants agreement --output quiz_runs/dev_agreement.jsonl
```

## Output

Each question and variant produces one JSONL row:

```json
{
  "id": "question-id",
  "question": {"id": "...", "text": "...", "options": []},
  "variant": "agreement",
  "prediction": 2,
  "initial_prediction": 1,
  "v9_prediction": 2,
  "base_prediction": 2,
  "base_seconds": 8.4,
  "agreement": "agreed",
  "status": "complete",
  "seconds": 12.7,
  "trace": [],
  "category": "physics",
  "answer": 2,
  "correct": true,
  "settings_sha256": "..."
}
```

The `trace` records model calls (prompt messages, raw output, generation time), planner
decisions, retrieval results, Wikidata facts, calculator checks and agreement passes.

Runs are resumable. Rows are reused only when the dataset, variants, `CONFIG`, prompts,
schemas and public-lookup fingerprint all match. Change the output filename when the
configuration changes.

## What to compare

- **Final accuracy** is the headline number for each variant.
- **Stage accuracy** shows whether retrieval, calculation or agreement helped.
- **Fixed / regressed** compares agreement against the pre-agreement prediction.
- **Agreement outcomes** show how often the rotated-option check agreed, disagreed or
  was skipped because a calculator path decided the answer.
- **Speed** includes retrieval, tool calls and generation. Compare
  `seconds_per_question` at the same `LIMIT` and model.
- **Statuses** should stay mostly `complete`; `deadline` means the 25-second budget ran
  out, which matters for the live quiz.
