# NLP 2026 – Quiz Agent

An agentic question-answering system that plays the *Million Token Question* quiz
with open-weights LLMs (<= 14B parameters). The solvers are DSPy modules, evaluation
uses `dspy.Evaluate`, and runs are logged with MLflow's DSPy integration.

## Setup

```bash
mamba create env -n nlp-project python=3.10
mamba activate nlp-project
pip install -e .
```

For the optional cross-encoder reranker:

```bash
pip install -e ".[rerank]"
```

Credentials for the quiz server go in environment variables:
`MTQ_USERNAME`, `MTQ_PASSWORD`.

## Language model

There is no custom backend. `dspy.LM` speaks to any OpenAI-compatible endpoint,
so a local vLLM server works like this:

```bash
export QUIZ_MODEL=openai/Qwen/Qwen3.5-9B
export QUIZ_API_BASE=http://localhost:8000/v1
export QUIZ_API_KEY=EMPTY
```

Hosted models work too, for example `QUIZ_MODEL=openai/gpt-4o-mini`.
`QUIZ_TEMPERATURE` defaults to `0` and `QUIZ_MAX_TOKENS` to `512`.

## Solvers

All solvers take one input, `question`, formatted as the question text followed by
`id: text` option lines:

| Name | Module | What it does |
| --- | --- | --- |
| `baseline` | `quiz/solvers/baseline.py` | One LM call, no retrieval or tools |
| `rag` | `quiz/solvers/rag.py` | Writes a Wikipedia query, retrieves ranked passages (BM25 or dense), answers with evidence |
| `agent` | `quiz/solvers/agent.py` | A `dspy.ReAct` loop with Wikipedia, Wikidata, calculator, equation and signed-add tools |

The RAG pipeline lives in `quiz/rag/`. `bm25.py` and `dense.py` are general
index/search backends (`BM25Index` / `DenseIndex`, plus `index()` and `search()`
helpers); `retriever.py` composes them with Wikipedia article fetching, chunking
and optional cross-encoder reranking.

BM25 is the default and needs no extra dependencies. For dense embedding search:

```bash
pip install -e ".[dense]"
export QUIZ_RETRIEVER=dense
```

`QUIZ_DENSE_MODEL` selects the SentenceTransformers model. Set `QUIZ_RERANK=1`
(after installing `.[rerank]`) to rerank the top candidates with a cross-encoder.
Tools are plain functions exposed as `dspy.Tool` objects in `quiz/tools.py`.

## Evaluate

```bash
python -m quiz.evaluate --solver baseline --limit 20
python -m quiz.evaluate --solver rag --limit 50 --threads 4 --table
python -m quiz.evaluate --solver agent --all
```

Each run writes `metrics/<solver>_<timestamp>.json` with the summary and per-question
results. MLflow logs the accuracy and DSPy traces to a local SQLite database
(`mlflow.db`) by default. Inspect them with:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Use `--no-mlflow` for an offline run, `--data` to choose another JSONL file, and
`--model` to override `QUIZ_MODEL`.

You can also run an evaluation directly from Python, without the CLI:

```python
from quiz.data import load_examples
from quiz.evaluate import run_evaluation
from quiz.lm import configure
from quiz.solvers import build_solver

configure()
examples = load_examples("data/eval/dev.jsonl", limit=20)
result, summary, metrics_path = run_evaluation(
    build_solver("rag"),
    examples,
    solver_name="rag",
    data="data/eval/dev.jsonl",
    no_mlflow=True,
)
```

### Local vLLM notebook

`vllm_evaluate.ipynb` starts a local vLLM server, points the framework at it, and
runs the evaluation with the solver selected in the first cell. It is intended for
a Linux/CUDA machine:

```bash
pip install -e ".[vllm]"
jupyter lab vllm_evaluate.ipynb
```

Set `START_SERVER = False` in the notebook to reuse an endpoint that is already
running. The server log is written to `data/vllm_server.log`.

## Play a round

```bash
python - <<'PY'
from quiz.client import QuizClientAPI
from quiz.lm import configure
from quiz.play import play
from quiz.solvers import build_solver

configure()
play(QuizClientAPI(), build_solver("rag"), per_category=1)
PY
```

The live log is saved under `data/runs/`. Only text mode is implemented; `quiz/voice.py`
is still a stub.

## Layout

```text
quiz/
  client/      HTTPS and local quiz clients (unchanged)
  data.py      JSONL -> dspy.Example
  evaluate.py  dspy.Evaluate CLI + MLflow
  lm.py        dspy.LM setup from environment variables
  metrics/     metric functions for dspy.Evaluate
  play.py      live game loop
  rag/         Wikipedia fetching, BM25/dense indexes, chunking, reranker
  solvers/     baseline, RAG and tool-using DSPy modules
  tools.py     dspy.Tool definitions (Wikipedia, Wikidata, calculator, ...)
```
