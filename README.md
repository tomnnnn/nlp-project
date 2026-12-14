# NLP 2026 – Quiz Agent

An agentic question-answering system that plays the *Million Token Question* quiz with
open-weights LLMs (<= 14B parameters). The implementation is the final notebook
pipeline, moved into reusable building blocks under `quiz/`. Evaluation is a separate
benchmark notebook, `Quiz_Agent_Evaluation.ipynb`, which compares every solver stage.

## Setup

```bash
mamba create -n nlp-project python=3.10
mamba activate nlp-project
pip install -e ".[model,eval]"
```

`.[model]` installs `vllm`, `torch` and `transformers`. The optional
`.[voice]` extra adds SciPy for Whisper transcription.

The model and reranker are read from the Hugging Face cache. Set
`ALLOW_MODEL_DOWNLOAD = True` in the notebook when the weights are not cached yet.

Credentials for the quiz server go in environment variables:
`MTQ_USERNAME`, `MTQ_PASSWORD`.

## Layout

```text
quiz/
  config.py       shared CONFIG dictionary, solver variants and descriptions
  llm/            vLLM generation, structured outputs and the reranker backend
  state.py        per-question deadline, trace and single-agent executor
  formatting.py   question/evidence formatting
  prompts.py      policies, JSON schemas, planner and agreement helpers
  calculator.py   restricted calculator, equation, signed-add and formula checks
  lookup.py       optional public answer-key lookup
  client/         typed quiz API models, HTTPS client and local client
  retrieval/      Wikipedia/Wikidata API clients, BM25, reranker and retriever
  solver.py       full notebook pipeline and benchmark stages
  data.py         JSONL loading and category-balanced sampling
  evaluate.py     resumable evaluation and summaries
  course.py       live text/voice runs and rehearsal catalogue
```

`Quiz_Agent_Final.ipynb` is the original implementation kept as a reference.
`Quiz_Agent_Evaluation.ipynb` is the benchmark and report; it contains no solver
implementation.

## Model and solver

The backend loads `CONFIG["model_id"]` with vLLM and uses structured outputs
(guided decoding) to constrain generation to option IDs or a JSON schema. Qwen
thinking is disabled in the chat template. The same backend loads the optional
`cross-encoder/ms-marco-MiniLM-L6-v2` reranker with transformers.

`solver.solve` runs the final notebook pipeline:

1. answer once from the question alone;
2. plan and repeat Wikipedia/Wikidata searches, answering from evidence;
3. use calculator, equation, signed-add and formula checks when relevant;
4. re-ask twice with rotated options and keep only a stable answer.

The benchmark exposes four stages plus the optional answer-key lookup:

| Variant | What runs |
| --- | --- |
| `baseline` | Direct answer only |
| `wikipedia` | Direct answer plus planned searches |
| `calculator` | Searches plus calculator/formula refinement |
| `agreement` | Complete pipeline with rotated-option agreement |
| `dataset_lookup` | Public lookup, falling back to the complete pipeline |

## Evaluate

Run `Quiz_Agent_Evaluation.ipynb` on the GPU host. It loads the model in-process
with vLLM, so no separate `vllm serve` process is needed. vLLM requires a Linux
machine with an NVIDIA GPU; it does not run on macOS or CPU.

On the first run, set `ALLOW_MODEL_DOWNLOAD = True` in section 1 so vLLM can fetch
uncached weights. Later runs can use `False`. The notebook's `vllm_kwargs` control
GPU memory and context length; lower `max_model_len` or
`gpu_memory_utilization` if the model does not fit.

The notebook evaluates the selected variants on the selected datasets and reports:

- final accuracy and wall-clock speed per variant;
- intermediate stage accuracy (`initial`, `wikipedia`, `calculator`, `final`);
- accuracy per category;
- status, agreement and lookup diagnostics;
- a combined JSON summary in `quiz_runs/`.

The JSONL logs are resumable. Use a new output filename whenever the data or
configuration changes.

From Python:

```python
from quiz.evaluate import evaluate

summary = evaluate(
    "data/eval/dev.jsonl",
    output_path="quiz_runs/dev_agreement.jsonl",
    limit=20,
    variants=("baseline", "wikipedia", "calculator", "agreement"),
)
print(summary)
```

Or use the CLI:

```bash
python -m quiz.evaluate --data data/eval/dev.jsonl --limit 20 \
    --variants baseline,wikipedia,calculator,agreement
```

`test.jsonl` is treated as a frozen holdout: pass `--allow-holdout` (or
`allow_holdout=True`) explicitly.

The public answer-key lookup is included by default. Put
`public_mmlu_arc.jsonl.gz` beside the notebook to run `dataset_lookup`; when the file
is missing, the notebook skips that variant and still runs the other four.

## Play a round

`quiz.course` contains the course API and the live text/voice loop from the final
notebook:

```python
from quiz import config
from quiz.course import connect_course, course_status, run_course
from quiz.llm import load_models

config.CONFIG["model_id"] = "Qwen/Qwen3.5-9B"
load_models()
api = connect_course()
course_status(api)
run_course(api, mode="text", variant="agreement", per_category=1, max_minutes=5)
```

Run logs and the rehearsal question catalogue are written to `quiz_runs/`.

## Configuration

The notebook edits the shared `CONFIG` dict before loading the model:

```python
from quiz import config

config.CONFIG["model_id"] = "Qwen/Qwen3.5-2B"
config.CONFIG["budget_seconds"] = 25.0
config.CONFIG["max_tool_calls"] = 2
config.CONFIG["rerank"] = False
```

Useful keys include `cache_dir`, `vllm_kwargs`, `rerank`, `reranker_device`,
`budget_seconds`, `max_tool_calls`, `plan_tokens`, `articles_per_search`,
`chunk_words`, `overlap_words`, `bm25_candidates` and `passages`.
