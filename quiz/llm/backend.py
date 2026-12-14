"""Quiz answer backend.

vLLM generates the answer and plan completions; the optional cross-encoder
reranker still uses transformers because it is a sequence-classification model,
not a text generator. The backend keeps one process-wide instance so the GPU
model is loaded once.
"""
from __future__ import annotations

import time

from quiz import config, state as question_state

from .vllm import VLLM

__all__ = [
    "ModelBackend",
    "default_backend",
    "generate",
    "load_models",
    "model_call",
    "models_loaded",
]


class ModelBackend:
    """Owns the vLLM answer engine and the optional cross-encoder reranker."""

    def __init__(self, settings: dict | None = None):
        # Keep a reference to the shared dict so notebook overrides apply.
        self.config = config.CONFIG if settings is None else settings
        self.llm: VLLM | None = None
        self.answer_model = None
        self.answer_tokenizer = None
        self.reranker_model = None
        self.reranker_tokenizer = None
        self._loaded = False

    @property
    def loaded(self) -> bool:
        return self._loaded and self.llm is not None

    def load(self, allow_download: bool = False) -> None:
        """Load the vLLM engine and, when enabled, the reranker."""
        started = time.monotonic()
        print(
            "Loading models from the existing cache..."
            if not allow_download
            else "Loading models and downloading missing files...",
            flush=True,
        )
        import torch

        if not question_state.agent_ready():
            raise RuntimeError("The previous question is still finishing.")
        if not torch.cuda.is_available():
            raise RuntimeError("Load the vLLM model on the GPU VM, not on the local CPU.")
        torch.manual_seed(self.config["seed"])

        # Load the small reranker first. It fails quickly when it is not cached,
        # instead of after spending minutes loading the vLLM engine.
        if self.config["rerank"] and self.reranker_model is None:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            try:
                self.reranker_tokenizer = AutoTokenizer.from_pretrained(
                    self.config["reranker_id"],
                    cache_dir=self.config["cache_dir"],
                    local_files_only=not allow_download,
                )
                self.reranker_model = (
                    AutoModelForSequenceClassification.from_pretrained(
                        self.config["reranker_id"],
                        cache_dir=self.config["cache_dir"],
                        local_files_only=not allow_download,
                    )
                    .to(self.config["reranker_device"])
                    .eval()
                )
            except OSError as error:
                raise RuntimeError(
                    f"Could not load the reranker {self.config['reranker_id']}. "
                    "Set ALLOW_MODEL_DOWNLOAD=True for the first run, pre-download "
                    "it into the Hugging Face cache, or set config.CONFIG['rerank']=False."
                ) from error

        if self.llm is None:
            engine_kwargs = dict(self.config.get("vllm_kwargs") or {})
            self.llm = VLLM(
                model_name=self.config["model_id"],
                temperature=0.0,
                max_tokens=self.config["plan_tokens"],
                chat_template_kwargs=self.config.get("chat_template_kwargs"),
                **engine_kwargs,
            )
            # Force engine construction now so failures happen before a timed run.
            # vLLM uses huggingface_hub directly, so mirror the old
            # ``local_files_only`` contract through its offline switch.
            import os

            previous = os.environ.get("HF_HUB_OFFLINE")
            if not allow_download:
                os.environ["HF_HUB_OFFLINE"] = "1"
            try:
                self.answer_model = self.llm.engine
                self.answer_tokenizer = self.llm.tokenizer
            finally:
                if previous is None:
                    os.environ.pop("HF_HUB_OFFLINE", None)
                else:
                    os.environ["HF_HUB_OFFLINE"] = previous
        elif self.llm.model_name != self.config["model_id"]:
            raise RuntimeError("A different model is loaded. Use a fresh kernel to change models.")
        print(f"vLLM ready after {time.monotonic() - started:.1f}s", flush=True)

        self._loaded = True
        print(
            "Loaded:",
            self.config["model_id"],
            "| reranking:",
            self.config["rerank"],
            "| total loading seconds:",
            round(time.monotonic() - started, 1),
            flush=True,
        )

    def generate(
        self,
        messages: list[dict],
        state: question_state.QuestionState,
        max_tokens: int,
        choices=None,
        schema=None,
    ) -> str:
        """Generate a completion, optionally constrained to IDs or a JSON schema."""
        state.check()
        if self.llm is None:
            raise RuntimeError("Call load_models() first.")

        prompt = self.llm.render_chat(messages)
        prompt_tokens = len(self.llm.tokenizer.encode(prompt))
        if prompt_tokens > self.config["max_input_tokens"]:
            raise ValueError("Input exceeds the visible max_input_tokens setting.")

        state.check()
        raw = self.llm.generate(
            prompt,
            max_tokens=max_tokens,
            choices=choices,
            schema=schema,
        )
        state.check()
        return raw.strip()

    def model_call(
        self,
        stage: str,
        messages: list[dict],
        state: question_state.QuestionState,
        max_tokens: int,
        choices=None,
        schema=None,
    ) -> str:
        """Generate and record one model call in the question trace."""
        started = time.monotonic()
        raw = self.generate(messages, state, max_tokens, choices, schema)
        state.record(
            stage=stage,
            messages=messages,
            raw=raw,
            seconds=time.monotonic() - started,
        )
        return raw


_default_backend: ModelBackend | None = None


def default_backend() -> ModelBackend:
    """Return the process-wide backend instance, creating it on first use."""
    global _default_backend
    if _default_backend is None:
        _default_backend = ModelBackend()
    return _default_backend


def load_models(allow_download: bool = False) -> None:
    """Load the default backend's models."""
    default_backend().load(allow_download=allow_download)


def generate(messages, state, max_tokens, choices=None, schema=None) -> str:
    """Generate with the default backend."""
    return default_backend().generate(messages, state, max_tokens, choices, schema)


def model_call(stage, messages, state, max_tokens, choices=None, schema=None) -> str:
    """Generate with the default backend and record the call."""
    return default_backend().model_call(stage, messages, state, max_tokens, choices, schema)


def models_loaded() -> bool:
    """Whether the default backend has loaded a vLLM engine."""
    return _default_backend is not None and _default_backend.loaded
