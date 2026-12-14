"""Compatibility tests for vLLM's structured-output APIs."""
from __future__ import annotations

import sys
import types
import unittest
from unittest.mock import patch

from quiz.llm import VLLM


class FakeSamplingParams:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        return list(range(len(str(text))))


def fake_vllm_modules(sampling_attrs):
    sampling = types.ModuleType("vllm.sampling_params")
    for name, value in sampling_attrs.items():
        setattr(sampling, name, value)
    vllm = types.ModuleType("vllm")
    vllm.SamplingParams = FakeSamplingParams
    vllm.sampling_params = sampling
    return {"vllm": vllm, "vllm.sampling_params": sampling}


class StructuredOutputTests(unittest.TestCase):
    def setUp(self):
        self.llm = VLLM("fake/model", temperature=0.0, max_tokens=8)
        self.llm._engine = object()
        self.llm._tokenizer = FakeTokenizer()

    def run_with(self, sampling_attrs):
        modules = fake_vllm_modules(sampling_attrs)
        with patch.dict(sys.modules, modules):
            return self.llm._sampling_params(
                max_tokens=4,
                choices=[0, 1, 2, 3],
            )

    def test_new_structured_outputs_api(self):
        class StructuredOutputsParams:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        params = self.run_with({"StructuredOutputsParams": StructuredOutputsParams})
        constraint = params.kwargs["structured_outputs"]
        self.assertEqual(constraint.kwargs["choice"], ["0", "1", "2", "3"])
        self.assertEqual(params.kwargs["max_tokens"], 1)

    def test_old_guided_decoding_api(self):
        class GuidedDecodingParams:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        params = self.run_with({"GuidedDecodingParams": GuidedDecodingParams})
        constraint = params.kwargs["guided_decoding"]
        self.assertEqual(constraint.kwargs["choice"], ["0", "1", "2", "3"])

    def test_legacy_flat_fields(self):
        params = self.run_with({})
        self.assertEqual(params.kwargs["guided_choice"], ["0", "1", "2", "3"])


if __name__ == "__main__":
    unittest.main()
