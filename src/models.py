import json
import time

from config import CONFIG

answer_model = None
answer_tokenizer = None
reranker_model = None
reranker_tokenizer = None
json_tokenizer_data = None
_json_tokenizer = None


def is_loaded():
    return answer_model is not None


def loaded_model_id():
    return answer_model.config._name_or_path if answer_model is not None else CONFIG["model_id"]


def unload_models():
    """Release loaded models and clear the CUDA cache."""
    global answer_model, answer_tokenizer, reranker_model, reranker_tokenizer
    global json_tokenizer_data, _json_tokenizer
    import gc

    answer_model = answer_tokenizer = reranker_model = reranker_tokenizer = None
    json_tokenizer_data = _json_tokenizer = None
    gc.collect()
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_models(allow_download=False, model_id=None):
    """Load the answer model and optional reranker into module state."""
    global answer_model, answer_tokenizer, reranker_model, reranker_tokenizer
    global json_tokenizer_data, _json_tokenizer
    from lmformatenforcer.integrations.transformers import build_token_enforcer_tokenizer_data
    from agent import agent_ready

    model_id = model_id or CONFIG["model_id"]
    started = time.monotonic()
    print("Loading models from the existing cache..." if not allow_download else
          "Loading models and downloading missing files...", flush=True)
    import torch
    from transformers import (AutoModelForImageTextToText,
                              AutoModelForSequenceClassification, AutoTokenizer)
    if not agent_ready():
        raise RuntimeError("The previous question is still finishing.")
    if not torch.cuda.is_available():
        raise RuntimeError("Use a CUDA-enabled GPU kernel.")
    gpu = torch.cuda.get_device_properties(torch.cuda.current_device())
    if gpu.total_memory > 24 * 1024**3:
        raise RuntimeError(f"{gpu.name} exceeds the assignment's 24 GB GPU limit.")
    print(f"GPU: {gpu.name} ({gpu.total_memory / 1024**3:.2f} GiB reported by CUDA)", flush=True)
    torch.manual_seed(CONFIG["seed"])
    if answer_model is None:
        answer_tokenizer = AutoTokenizer.from_pretrained(
            model_id, cache_dir=CONFIG["cache_dir"], local_files_only=not allow_download)
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        answer_model = AutoModelForImageTextToText.from_pretrained(
            model_id, cache_dir=CONFIG["cache_dir"],
            dtype=dtype, device_map="cuda", local_files_only=not allow_download).eval()
    elif answer_model.config._name_or_path != model_id:
        raise RuntimeError("A different model is loaded. Use a fresh kernel to change models.")
    print(f"Qwen ready after {time.monotonic() - started:.1f}s", flush=True)
    if CONFIG["rerank"] and reranker_model is None:
        reranker_tokenizer = AutoTokenizer.from_pretrained(
            CONFIG["reranker_id"], cache_dir=CONFIG["cache_dir"], local_files_only=not allow_download)
        reranker_model = AutoModelForSequenceClassification.from_pretrained(
            CONFIG["reranker_id"], cache_dir=CONFIG["cache_dir"], local_files_only=not allow_download).to(
                CONFIG["reranker_device"]).eval()
    if _json_tokenizer is not answer_tokenizer:
        print("Preparing JSON output constraints...", flush=True)
        json_tokenizer_data = build_token_enforcer_tokenizer_data(answer_tokenizer)
        _json_tokenizer = answer_tokenizer
    print("Loaded:", model_id, "| reranking:", CONFIG["rerank"],
          "| total loading seconds:", round(time.monotonic() - started, 1), flush=True)


def generate(messages, state, max_tokens, choices=None, schema=None):
    """Generate a completion under the deadline, with optional forced choices or JSON schema."""
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    state.check()
    if answer_model is None:
        raise RuntimeError("Call load_models() first.")

    class StopAtDeadline(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            if state.cancel.is_set() or time.monotonic() >= state.deadline:
                return True
            if schema is not None:
                raw = answer_tokenizer.decode(input_ids[0, input_length:], skip_special_tokens=True)
                try:
                    return isinstance(json.loads(raw), dict)
                except json.JSONDecodeError:
                    pass
            return False

    text = answer_tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inputs = answer_tokenizer(text, return_tensors="pt").to(answer_model.device)
    input_length = inputs["input_ids"].shape[1]
    if input_length > CONFIG["max_input_tokens"]:
        raise ValueError("Input exceeds the visible max_input_tokens setting.")
    kwargs = {}
    if choices is not None:
        sequences = [answer_tokenizer.encode(str(c), add_special_tokens=False) for c in choices]
        eos = answer_tokenizer.eos_token_id

        def allowed_tokens(batch_id, tokens):
            prefix = tokens[input_length:].tolist()
            allowed = set()
            for sequence in sequences:
                if sequence[:len(prefix)] == prefix:
                    allowed.add(sequence[len(prefix)] if len(prefix) < len(sequence) else eos)
            return list(allowed) or [eos]

        kwargs["prefix_allowed_tokens_fn"] = allowed_tokens
        max_tokens = max(map(len, sequences)) + 1
    elif schema is not None:
        from lmformatenforcer import JsonSchemaParser
        from lmformatenforcer.integrations.transformers import build_transformers_prefix_allowed_tokens_fn

        if json_tokenizer_data is None or _json_tokenizer is not answer_tokenizer:
            raise RuntimeError("Run load_models() to prepare JSON output constraints.")
        kwargs["prefix_allowed_tokens_fn"] = build_transformers_prefix_allowed_tokens_fn(
            json_tokenizer_data, JsonSchemaParser(schema))
    state.check()
    with torch.inference_mode():
        output = answer_model.generate(
            **inputs, max_new_tokens=max_tokens, do_sample=False,
            pad_token_id=(answer_tokenizer.pad_token_id if answer_tokenizer.pad_token_id is not None
                          else answer_tokenizer.eos_token_id),
            stopping_criteria=StoppingCriteriaList([StopAtDeadline()]), **kwargs)
    state.check()
    return answer_tokenizer.decode(output[0, input_length:], skip_special_tokens=True).strip()


def model_call(stage, messages, state, max_tokens, choices=None, schema=None):
    """Run generate(), record the trace event, and return the raw text."""
    started = time.monotonic()
    raw = generate(messages, state, max_tokens, choices, schema)
    state.record(stage=stage, messages=messages, raw=raw,
                 seconds=time.monotonic() - started)
    return raw
