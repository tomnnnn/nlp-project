"""vLLM backend.

Runs an open-weights model from Hugging Face locally on the GPU with vLLM.
The engine is created lazily on first use, so importing the package does not
require a GPU or even the ``vllm`` package to be installed.

The quiz solver needs two kinds of constrained output: one of a small set of
option IDs, and a JSON object matching a schema. Both are enforced by vLLM's
structured-output API, so invalid answers never reach the parser.
"""
from __future__ import annotations

from typing import Any

from .base import LLM


class VLLM(LLM):
    """Generate text with a local model loaded by vLLM.

    Parameters
    ----------
    model_name:
        Hugging Face model id or path, e.g. ``"Qwen/Qwen3.5-9B"``.
    temperature:
        Default sampling temperature. Use ``0`` for greedy decoding.
    max_tokens:
        Default maximum number of generated tokens.
    chat_template_kwargs:
        Extra keyword arguments forwarded to the tokenizer's chat template,
        e.g. ``{"enable_thinking": False}`` for Qwen.
    **engine_kwargs:
        Extra keyword arguments forwarded to ``vllm.LLM`` (for example
        ``tensor_parallel_size``, ``gpu_memory_utilization`` or ``dtype``).
    """

    def __init__(
        self,
        model_name: str,
        temperature: float = 0.7,
        max_tokens: int = 512,
        chat_template_kwargs: dict[str, Any] | None = None,
        **engine_kwargs: Any,
    ):
        super().__init__(model_name=model_name, temperature=temperature)
        self.max_tokens = max_tokens
        self.chat_template_kwargs = dict(chat_template_kwargs or {})
        self.engine_kwargs = engine_kwargs
        self._engine = None
        self._tokenizer = None

    @property
    def engine(self):
        """Load the vLLM engine on first access."""
        if self._engine is None:
            from vllm import LLM as VLLMEngine

            self._engine = VLLMEngine(model=self.model_name, **self.engine_kwargs)
            self._tokenizer = self._engine.get_tokenizer()
        return self._engine

    @property
    def tokenizer(self):
        """The tokenizer that belongs to the loaded engine."""
        self.engine  # make sure the tokenizer is available
        return self._tokenizer

    def render_chat(self, messages: list[dict[str, str]]) -> str:
        """Apply the model's chat template, with a plain-text fallback."""
        template_kwargs: dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": True,
            **self.chat_template_kwargs,
        }
        if self.tools:
            template_kwargs["tools"] = self.tools

        tokenizer = self.tokenizer
        if getattr(tokenizer, "chat_template", None):
            try:
                return tokenizer.apply_chat_template(messages, **template_kwargs)
            except TypeError:
                # Older tokenizers may not accept optional template arguments.
                for key in ("tools", "enable_thinking"):
                    template_kwargs.pop(key, None)
                return tokenizer.apply_chat_template(messages, **template_kwargs)

        return "\n".join(
            [f"{message['role']}: {message['content']}" for message in messages]
            + ["assistant:"]
        )

    @staticmethod
    def _constraint_params(choices=None, schema=None) -> dict[str, Any]:
        """Build the vLLM structured-output arguments.

        vLLM 0.12 removed ``GuidedDecodingParams`` and renamed
        ``guided_decoding`` to ``structured_outputs``. Older releases still use
        the guided-decoding names, so select whichever API this install has.
        """
        if choices is None and schema is None:
            return {}

        from vllm import sampling_params as sampling

        def build(name: str):
            cls = getattr(sampling, name)
            if choices is not None:
                return cls(choice=[str(choice) for choice in choices])
            return cls(json=schema)

        if hasattr(sampling, "StructuredOutputsParams"):
            return {"structured_outputs": build("StructuredOutputsParams")}
        if hasattr(sampling, "GuidedDecodingParams"):
            return {"guided_decoding": build("GuidedDecodingParams")}
        # Very old vLLM releases accepted flat guided_* fields.
        if choices is not None:
            return {"guided_choice": [str(choice) for choice in choices]}
        return {"guided_json": schema}

    def _sampling_params(
        self,
        *,
        max_tokens: int | None = None,
        choices=None,
        schema=None,
        **kwargs: Any,
    ):
        from vllm import SamplingParams

        params: dict[str, Any] = {
            "temperature": self.temperature,
            "max_tokens": self.max_tokens if max_tokens is None else max_tokens,
            **kwargs,
        }
        params.update(self._constraint_params(choices=choices, schema=schema))
        if choices is not None:
            # A constrained choice ends as soon as the choice is complete. Keep
            # the limit just large enough for the longest option.
            params["max_tokens"] = max(
                len(self.tokenizer.encode(str(choice), add_special_tokens=False))
                for choice in choices
            )
        return SamplingParams(**params)

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int | None = None,
        choices=None,
        schema=None,
        **kwargs: Any,
    ) -> str:
        """Complete a single prompt and return the generated text.

        ``choices`` constrains the output to one exact string; ``schema``
        constrains it to JSON matching that schema.
        """
        params = self._sampling_params(
            max_tokens=max_tokens,
            choices=choices,
            schema=schema,
            **kwargs,
        )
        outputs = self.engine.generate([prompt], params, use_tqdm=False)
        return outputs[0].outputs[0].text

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int | None = None,
        choices=None,
        schema=None,
        **kwargs: Any,
    ) -> dict[str, str]:
        """Complete a conversation and return the assistant message."""
        prompt = self.render_chat(self.with_system_prompt(messages))
        content = self.generate(
            prompt,
            max_tokens=max_tokens,
            choices=choices,
            schema=schema,
            **kwargs,
        )
        return {"role": "assistant", "content": content}
