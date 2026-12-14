"""Local Hugging Face model backend.

This is the direct transformers backend from the final notebook.  It loads the
answer model and the optional cross-encoder reranker, disables Qwen thinking,
and constrains generation to a list of option IDs or a JSON schema.

The module keeps one default backend so existing notebook-style code can call
``load_models()`` / ``generate()`` / ``model_call()`` directly.  A custom
instance is available for tests or for running more than one backend::

    backend = ModelBackend()
    backend.load()
    backend.model_call("initial", messages, state, 4, choices=[0, 1])
"""
from __future__ import annotations

import json
import time

from quiz import config, state as question_state

__all__ = [
    "ModelBackend",
    "default_backend",
    "generate",
    "load_models",
    "model_call",
    "models_loaded",
]


class ModelBackend:
    """Owns the answer model, tokenizer and optional reranker."""

    def __init__(self, settings: dict | None = None):
        # Keep a reference to the shared dict so notebook overrides apply.
        self.config = config.CONFIG if settings is None else settings
        self.answer_model = None
        self.answer_tokenizer = None
        self.reranker_model = None
        self.reranker_tokenizer = None
        self.json_tokenizer_data = None
        self._json_tokenizer = None

    @property
    def loaded(self) -> bool:
        return self.answer_model is not None

    def load(self, allow_download: bool = False) -> None:
        """Load the answer model and, when enabled, the reranker."""
        from lmformatenforcer.integrations.transformers import (
            build_token_enforcer_tokenizer_data,
        )

        started = time.monotonic()
        print(
            "Loading models from the existing cache..."
            if not allow_download
            else "Loading models and downloading missing files...",
            flush=True,
        )
        import torch
        from transformers import (
            AutoModelForImageTextToText,
            AutoModelForSequenceClassification,
            AutoTokenizer,
        )

        if not question_state.agent_ready():
            raise RuntimeError("The previous question is still finishing.")
        if not torch.cuda.is_available():
            raise RuntimeError("Load this model on the GPU VM, not on the local CPU.")
        torch.manual_seed(self.config["seed"])
        if self.answer_model is None:
            self.answer_tokenizer = AutoTokenizer.from_pretrained(
                self.config["model_id"],
                cache_dir=self.config["cache_dir"],
                local_files_only=not allow_download,
            )
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            self.answer_model = AutoModelForImageTextToText.from_pretrained(
                self.config["model_id"],
                cache_dir=self.config["cache_dir"],
                dtype=dtype,
                device_map="cuda",
                local_files_only=not allow_download,
            ).eval()
        elif self.answer_model.config._name_or_path != self.config["model_id"]:
            raise RuntimeError("A different model is loaded. Use a fresh kernel to change models.")
        print(f"Qwen ready after {time.monotonic() - started:.1f}s", flush=True)
        if self.config["rerank"] and self.reranker_model is None:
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
        if self._json_tokenizer is not self.answer_tokenizer:
            print("Preparing JSON output constraints...", flush=True)
            self.json_tokenizer_data = build_token_enforcer_tokenizer_data(self.answer_tokenizer)
            self._json_tokenizer = self.answer_tokenizer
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
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList

        state.check()
        if self.answer_model is None:
            raise RuntimeError("Call load_models() first.")

        class StopAtDeadline(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                if state.cancel.is_set() or time.monotonic() >= state.deadline:
                    return True
                if schema is not None:
                    raw = self.answer_tokenizer.decode(
                        input_ids[0, input_length:], skip_special_tokens=True
                    )
                    try:
                        return isinstance(json.loads(raw), dict)
                    except json.JSONDecodeError:
                        pass
                return False

        text = self.answer_tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        inputs = self.answer_tokenizer(text, return_tensors="pt").to(self.answer_model.device)
        input_length = inputs["input_ids"].shape[1]
        if input_length > self.config["max_input_tokens"]:
            raise ValueError("Input exceeds the visible max_input_tokens setting.")
        kwargs = {}
        if choices is not None:
            sequences = [
                self.answer_tokenizer.encode(str(choice), add_special_tokens=False)
                for choice in choices
            ]
            eos = self.answer_tokenizer.eos_token_id

            def allowed_tokens(batch_id, tokens):
                prefix = tokens[input_length:].tolist()
                allowed = set()
                for sequence in sequences:
                    if sequence[: len(prefix)] == prefix:
                        allowed.add(sequence[len(prefix)] if len(prefix) < len(sequence) else eos)
                return list(allowed) or [eos]

            kwargs["prefix_allowed_tokens_fn"] = allowed_tokens
            max_tokens = max(map(len, sequences)) + 1
        elif schema is not None:
            from lmformatenforcer import JsonSchemaParser
            from lmformatenforcer.integrations.transformers import (
                build_transformers_prefix_allowed_tokens_fn,
            )

            if self.json_tokenizer_data is None or self._json_tokenizer is not self.answer_tokenizer:
                raise RuntimeError("Run load_models() to prepare JSON output constraints.")
            kwargs["prefix_allowed_tokens_fn"] = build_transformers_prefix_allowed_tokens_fn(
                self.json_tokenizer_data, JsonSchemaParser(schema)
            )
        state.check()
        with torch.inference_mode():
            output = self.answer_model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=False,
                pad_token_id=(
                    self.answer_tokenizer.pad_token_id
                    if self.answer_tokenizer.pad_token_id is not None
                    else self.answer_tokenizer.eos_token_id
                ),
                stopping_criteria=StoppingCriteriaList([StopAtDeadline()]),
                **kwargs,
            )
        state.check()
        return self.answer_tokenizer.decode(
            output[0, input_length:], skip_special_tokens=True
        ).strip()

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
    """Whether the default backend has loaded an answer model."""
    return _default_backend is not None and _default_backend.loaded
