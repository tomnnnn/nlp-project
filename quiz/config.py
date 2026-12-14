"""Runtime configuration for the quiz agent.

The values mirror the final notebook (``Quiz_Agent_Final.ipynb``).  A notebook
or script can override any key in :data:`CONFIG` before loading the model, for
example::

    from quiz import config

    config.CONFIG["model_id"] = "Qwen/Qwen3.5-2B"
    config.CONFIG["budget_seconds"] = 40.0
    config.CONFIG["rerank"] = False
"""
from __future__ import annotations

from pathlib import Path

CONFIG = {
    "workflow_version": "final_public_lookup_v1",
    "final_reserve_seconds": 2.0,
    "model_id": "Qwen/Qwen3.5-9B",
    "reranker_id": "cross-encoder/ms-marco-MiniLM-L6-v2",
    "cache_dir": str(Path.home() / ".cache/huggingface/hub"),
    # Optional keyword arguments for vllm.LLM, e.g. tensor_parallel_size or
    # gpu_memory_utilization. The defaults suit a single quiz-sized GPU.
    "vllm_kwargs": {},
    # Qwen needs its thinking mode disabled, exactly as in the final notebook.
    "chat_template_kwargs": {"enable_thinking": False},
    "rerank": True,
    "reranker_device": "cpu",
    "reranker_query_tokens": 192,
    "budget_seconds": 25.0,
    "max_tool_calls": 2,
    "plan_tokens": 128,
    "max_input_tokens": 35000,
    "articles_per_search": 3,
    "http_timeout": 3.0,
    "chunk_words": 200,
    "overlap_words": 40,
    "bm25_candidates": 16,
    "passages": 3,
    "seed": 42,
    "calculator_nearest_relative": 0.02,
}

# Enable only when intentionally testing the public answer-key lookup.
ENABLE_PUBLIC_LOOKUP = True
PUBLIC_LOOKUP_PATH = Path("public_mmlu_arc.jsonl.gz")

# Solver stages exposed by the benchmark.  ``agreement`` is the complete final
# notebook pipeline, while the others stop after an earlier stage.
VARIANTS = ("baseline", "wikipedia", "calculator", "agreement", "dataset_lookup")
DEFAULT_VARIANT = "agreement"

# Maps a benchmark variant to the pipeline stage where its worker stops.
STAGE_BY_VARIANT = {
    "baseline": "initial",
    "wikipedia": "wikipedia",
    "calculator": "calculator",
    "agreement": "agreement",
    "dataset_lookup": "agreement",
}

VARIANT_DESCRIPTIONS = {
    "baseline": "One direct answer from the question alone.",
    "wikipedia": "Initial answer plus planned Wikipedia/Wikidata searches.",
    "calculator": "Wikipedia stage plus calculator, signed-add and formula checks.",
    "agreement": "Full notebook pipeline including rotated-option agreement.",
    "dataset_lookup": "Public answer-key lookup, falling back to the full pipeline.",
}
