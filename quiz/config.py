"""Configuration read from environment variables.

The model is any LiteLLM/OpenAI-compatible endpoint. For a local vLLM server:

    QUIZ_MODEL=openai/Qwen/Qwen3.5-9B
    QUIZ_API_BASE=http://localhost:8000/v1
    QUIZ_API_KEY=EMPTY

Everything else has a sensible default, so no backend package is needed.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "eval"
RUNS_DIR = ROOT / "data" / "runs"
METRICS_DIR = ROOT / "metrics"

# --- language model ---------------------------------------------------------

MODEL = os.environ.get("QUIZ_MODEL", "openai/Qwen/Qwen3.5-9B")
API_BASE = os.environ.get("QUIZ_API_BASE") or os.environ.get("OPENAI_BASE_URL")
API_KEY = os.environ.get("QUIZ_API_KEY") or os.environ.get("OPENAI_API_KEY") or "EMPTY"
TEMPERATURE = float(os.environ.get("QUIZ_TEMPERATURE", "0"))
# A ReAct turn needs room for its thought and the submit call; direct solvers
# still stop after a short answer and do not use the whole budget.
MAX_TOKENS = int(os.environ.get("QUIZ_MAX_TOKENS", "2048"))
MAX_ITERS = int(os.environ.get("QUIZ_MAX_ITERS", "6"))
# Qwen-style local models put reasoning before the structured ReAct output.
# The DSPy XML adapter expects a leading <think> tag, so a bare </think> from
# vLLM breaks tool-call parsing. Disable thinking for these models.
DISABLE_THINKING = os.environ.get("QUIZ_DISABLE_THINKING", "0").lower() in {
    "1", "true", "yes",
}

# --- MLflow ----------------------------------------------------------------

MLFLOW_TRACKING_URI = os.environ.get(
    "MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}"
)
MLFLOW_EXPERIMENT = os.environ.get("MLFLOW_EXPERIMENT", "quiz")

# --- Wikipedia / RAG -------------------------------------------------------

WIKI_API = "https://en.wikipedia.org/w/api.php"
WIKIDATA_API = "https://www.wikidata.org/w/api.php"
USER_AGENT = "NLPQuizAgent/1.0 (https://github.com/tomnnnn/nlp-project)"
HTTP_TIMEOUT = float(os.environ.get("QUIZ_HTTP_TIMEOUT", "5"))
ARTICLES_PER_SEARCH = int(os.environ.get("QUIZ_ARTICLES", "3"))
CHUNK_WORDS = int(os.environ.get("QUIZ_CHUNK_WORDS", "200"))
OVERLAP_WORDS = int(os.environ.get("QUIZ_OVERLAP_WORDS", "40"))
BM25_CANDIDATES = int(os.environ.get("QUIZ_BM25_CANDIDATES", "16"))
PASSAGES = int(os.environ.get("QUIZ_PASSAGES", "3"))
RERANK = os.environ.get("QUIZ_RERANK", "0").lower() in {"1", "true", "yes"}
RERANKER_MODEL = os.environ.get(
    "QUIZ_RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L6-v2"
)
RERANKER_DEVICE = os.environ.get("QUIZ_RERANKER_DEVICE", "cpu")

# ``bm25`` (default) or ``dense``. Dense retrieval is optional.
RETRIEVER = os.environ.get("QUIZ_RETRIEVER", "bm25").lower()
DENSE_MODEL = os.environ.get(
    "QUIZ_DENSE_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
DENSE_DEVICE = os.environ.get("QUIZ_DENSE_DEVICE", "cpu")
DENSE_BATCH_SIZE = int(os.environ.get("QUIZ_DENSE_BATCH_SIZE", "32"))

# --- offline RAG (rag-local corpus and indexes) ----------------------------

# ``bm25``, ``dense`` or ``hybrid``. The index folders are built with
# ``scripts/build_index.py`` / ``scripts/build_dense_index.py``.
OFFLINE_RETRIEVER = os.environ.get("QUIZ_OFFLINE_RETRIEVER", "bm25").lower()
OFFLINE_CORPUS = Path(
    os.environ.get("QUIZ_OFFLINE_CORPUS", ROOT / "data" / "corpus" / "simplewiki.jsonl")
)
OFFLINE_BM25_INDEX = Path(
    os.environ.get("QUIZ_OFFLINE_BM25_INDEX", ROOT / "data" / "index" / "bm25_simplewiki")
)
OFFLINE_DENSE_INDEX = Path(
    os.environ.get("QUIZ_OFFLINE_DENSE_INDEX", ROOT / "data" / "index" / "dense_simplewiki")
)
OFFLINE_PASSAGES = int(os.environ.get("QUIZ_OFFLINE_PASSAGES", "5"))
OFFLINE_MAX_CHARS = int(os.environ.get("QUIZ_OFFLINE_MAX_CHARS", "600"))
