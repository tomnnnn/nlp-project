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


def build_lm(
    model: str | None = None,
    *,
    api_base: str | None = None,
    api_key: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    disable_thinking: bool | None = None,
    **overrides: Any,
) -> dspy.LM:
    """Create the LM.

    Explicit arguments win; omitted values are read from ``QUIZ_*`` so the CLI
    still works without extra plumbing. ``model`` is a LiteLLM model string,
    e.g. ``"openai/Qwen/Qwen3.5-9B"`` or ``"openai/gpt-4o-mini"``.
    """
    kwargs: dict[str, Any] = {
        "temperature": config.TEMPERATURE if temperature is None else temperature,
        "max_tokens": config.MAX_TOKENS if max_tokens is None else max_tokens,
        "api_key": config.API_KEY if api_key is None else api_key,
    }
    if "model_type" in inspect.signature(dspy.LM).parameters:
        # vLLM and most OpenAI-compatible servers expose /chat/completions.
        kwargs["model_type"] = "chat"
    base = config.API_BASE if api_base is None else api_base
    if base:
        kwargs["api_base"] = base
    kwargs.update(overrides)
    thinking = config.DISABLE_THINKING if disable_thinking is None else disable_thinking
    if thinking:
        extra_body = kwargs.setdefault("extra_body", {})
        template_kwargs = extra_body.setdefault("chat_template_kwargs", {})
        template_kwargs.setdefault("enable_thinking", False)
    return dspy.LM(model or config.MODEL, **kwargs)


def configure(model: str | None = None, **overrides: Any) -> dspy.LM:
    """Build the LM and install it as DSPy's default."""
    lm = build_lm(model=model, **overrides)
    dspy.configure(lm=lm)
    return lm
