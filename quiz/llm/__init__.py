"""Language models and the quiz answer backend.

``LLM`` is the backend-agnostic interface, ``VLLM`` is the local vLLM
implementation, and ``ModelBackend`` wires generation to the quiz deadlines,
traces and prompt constraints.
"""

from .backend import (
    ModelBackend,
    default_backend,
    generate,
    load_models,
    model_call,
    models_loaded,
)
from .base import LLM
from .vllm import VLLM

__all__ = [
    "LLM",
    "ModelBackend",
    "VLLM",
    "default_backend",
    "generate",
    "load_models",
    "model_call",
    "models_loaded",
]
