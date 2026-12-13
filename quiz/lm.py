"""Build and install the DSPy language model.

DSPy's ``dspy.LM`` handles OpenAI-compatible endpoints, so an vLLM server is
configured with ``dspy.LM("openai/<model>", api_base=...)``. There is no local
backend class to maintain.
"""
from __future__ import annotations

import inspect
from typing import Any

import dspy

from quiz import config


def build_lm(model: str | None = None, **overrides: Any) -> dspy.LM:
    """Create the LM from ``QUIZ_*`` environment variables.

    ``model`` is a LiteLLM model string, e.g. ``"openai/Qwen/Qwen3.5-9B"`` or
    ``"openai/gpt-4o-mini"``. Extra keyword arguments go to ``dspy.LM``.
    """
    kwargs: dict[str, Any] = {
        "temperature": config.TEMPERATURE,
        "max_tokens": config.MAX_TOKENS,
        "api_key": config.API_KEY,
    }
    if "model_type" in inspect.signature(dspy.LM).parameters:
        # vLLM and most OpenAI-compatible servers expose /chat/completions.
        kwargs["model_type"] = "chat"
    if config.API_BASE:
        kwargs["api_base"] = config.API_BASE
    kwargs.update(overrides)
    if config.DISABLE_THINKING:
        extra_body = kwargs.setdefault("extra_body", {})
        template_kwargs = extra_body.setdefault("chat_template_kwargs", {})
        template_kwargs.setdefault("enable_thinking", False)
    return dspy.LM(model or config.MODEL, **kwargs)


def configure(model: str | None = None, **overrides: Any) -> dspy.LM:
    """Build the LM and install it as DSPy's default."""
    lm = build_lm(model=model, **overrides)
    dspy.configure(lm=lm)
    return lm
