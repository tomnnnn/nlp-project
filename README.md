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

For the optional offline RAG index (BM25 over Simple English Wikipedia):

```bash
pip install -e ".[offline]"
python scripts/build_corpus.py --limit 10000   # omit --limit for the full corpus
python scripts/build_index.py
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
`QUIZ_TEMPERATURE` defaults to `0` and `QUIZ_MAX_TOKENS` to `2048`. The larger
token budget leaves room for a ReAct thought plus its tool call; the direct
solvers still stop after a short answer.

For Qwen3/Qwen3.5 on vLLM, disable the thinking block so DSPy's ReAct XML
parser receives clean tool-call output:

```bash
export QUIZ_DISABLE_THINKING=1
```

The vLLM notebook sets this by default (`DISABLE_THINKING = True`). If the agent
still gets a malformed or truncated ReAct turn, it logs the failure and falls
back to a direct answer instead of losing the question. Raise
`QUIZ_MAX_TOKENS` (and the server's `--max-model-len`) if the log says the LM
response was truncated.

## Solvers

All solvers take one input, `question`, formatted as the question text followed by
`id: text` option lines:

| Name | Module | What it does |
| --- | --- | --- |
| `baseline` | `quiz/solvers/baseline.py` | One LM call, no retrieval or tools |
| `rag` | `quiz/solvers/rag.py` | Writes a Wikipedia query, retrieves ranked passages online, answers with evidence |
| `offline_rag` | `quiz/solvers/offline_rag.py` | Same fixed-RAG loop, but retrieves from the local Simple English Wikipedia index |
| `wikipedia` | `quiz/solvers/wikipedia.py` | Plans and repeats Wikipedia/Wikidata lookups, answering from accumulated evidence |
| `calculator` | `quiz/solvers/calculator.py` | Calculator, equation, signed-integer and formula checks over numeric options |
| `agreement` | `quiz/solvers/agreement.py` | Re-asks with rotated options and keeps only a stable answer |
| `agent` | `quiz/solvers/agent.py` | A `dspy.ReAct` loop with online Wikipedia/Wikidata, offline RAG, calculator, equation and signed-add tools |
| `notebook` | `quiz/solvers/notebook.py` | The final notebook pipeline: provisional answer, repeated search, calculation refinement, option-order agreement |

The tool-using solvers mirror the final `Quiz_Agent_Final.ipynb`: an initial
answer, a planner that chooses a Wikipedia/Wikidata/calculator action, repeated
lookups with different queries, numeric option matching, signed-representation
checks, formula checks, and the rotated-option agreement test. They are separate
modules so each strategy can also be evaluated on its own.

The online RAG pipeline lives in `quiz/rag/`. `bm25.py` and `dense.py` are general
index/search backends (`BM25Index` / `DenseIndex`, plus `index()` and `search()`
helpers); `retriever.py` composes them with Wikipedia article fetching, chunking
and optional cross-encoder reranking.

The offline implementation from the `rag-local` branch lives in `quiz/rag/offline/`.
It builds a chunk corpus from Simple English Wikipedia, then loads a BM25, dense
or hybrid index without network access:

```bash
pip install -e ".[offline]"          # bm25s + PyStemmer
python scripts/build_corpus.py       # data/corpus/simplewiki.jsonl
python scripts/build_index.py        # data/index/bm25_simplewiki
# optional dense index: pip install -e ".[dense]"
# python scripts/build_dense_index.py
```

```bash
export QUIZ_OFFLINE_RETRIEVER=bm25   # bm25, dense or hybrid
export QUIZ_OFFLINE_BM25_INDEX=data/index/bm25_simplewiki
export QUIZ_OFFLINE_PASSAGES=5
```

`quiz.rag.offline.SearchTool` wraps any offline retriever, and `quiz/tools.py`
exposes it as the `offline_rag` tool. Select agent tools explicitly with
`--tools offline_rag` or `--tools wikipedia,wikidata,offline_rag`.

Online BM25 is the default and needs no extra dependencies. For online dense
embedding search:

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
python -m quiz.evaluate --solver offline_rag --limit 20
python -m quiz.evaluate --solver wikipedia --limit 20
python -m quiz.evaluate --solver calculator --limit 20
python -m quiz.evaluate --solver agreement --limit 20
python -m quiz.evaluate --solver notebook --all
python -m quiz.evaluate --solver agent --all
python -m quiz.evaluate --solver agent --tools offline_rag --all
python -m quiz.evaluate --solver agent --tools wikipedia,wikidata,offline_rag --all
```

For `agent`, `wikipedia` and `notebook`, `--max-iters` controls the number of
tool turns or search rounds. `--tools` restricts the agent to a comma-separated
subset of `wikipedia`, `wikidata`, `calculator`, `check_equation`, `signed_add`
and `offline_rag`. Use `--offline-method`, `--offline-index` and
`--offline-dense-index` to override the offline index configuration.

### Tool subsets

The agent experiments are just explicit `build_solver` calls, so the solver and
its tools are visible in the notebook cell:

```python
build_solver("agent", tool_names=["offline_rag"], max_iters=6)
build_solver("agent", tool_names=["wikipedia", "wikidata"], max_iters=6)
build_solver(
    "agent",
    tool_names=["wikipedia", "wikidata", "offline_rag"],
    max_iters=6,
)
```

Each run writes `metrics/<solver>_<timestamp>.json` with the summary and per-question
results. MLflow logs overall and per-category accuracy, tags the run with the
categories, and stores DSPy traces in a local SQLite database (`mlflow.db`) by
default. Inspect them with:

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
runs the evaluation suite. It is intended for a Linux/CUDA machine:

```bash
pip install -e ".[vllm]"
jupyter lab vllm_evaluate.ipynb
```

The first cell contains every notebook setting: both model IDs, server,
decoding, evaluation, online retrieval and offline index/passages. No environment
variables or config reloads are needed. Set `START_SERVER = False` to reuse an
endpoint that is already serving the selected model. The server log is written to
`data/vllm_server.log`. Each experiment cell builds its solver explicitly, so the
solver name and tool list are visible where the run is configured.

There is one comparison section for Qwen3.5 2B and one for Qwen3.5 9B. Each runs
every individual solver (`baseline`, `rag`, `offline_rag`, `wikipedia`,
`calculator`, `agreement`, `notebook`) and the agent tool ablations, then reports
accuracy and wall-clock inference speed. The server is restarted when the model
changes; `seconds_per_question` includes retrieval and tool time. The final
section pivots accuracy and `seconds_per_question` by solver and model.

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
  rag/         online Wikipedia fetching plus general BM25/dense indexes
  rag/offline/ local corpus, BM25/dense/hybrid retrievers and SearchTool
  solvers/     baseline, online/offline RAG, repeated-search, calculator, agreement, ReAct and full-notebook modules
  tools.py     deterministic calculator/formula checks, offline search and dspy.Tool definitions
```
