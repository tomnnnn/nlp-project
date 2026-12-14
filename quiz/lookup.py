"""Optional public answer-key lookup.

The lookup matches a question together with every option, so a differently
formatted but otherwise identical question can be answered from the released
MMLU/ARC data.  Ambiguous or contradictory keys are ignored.
"""
from __future__ import annotations

import gzip
import hashlib
import html
import json
import unicodedata
from collections import Counter
from pathlib import Path

from quiz import config

__all__ = [
    "load_public_lookup",
    "lookup_key",
    "lookup_public_answer",
    "normalized_lookup_text",
    "prepare_variant_lookup",
]

_public_lookup_cache = None


def normalized_lookup_text(text: str) -> str:
    """Normalize formatting while preserving case, punctuation and mathematical notation."""
    text = unicodedata.normalize("NFC", html.unescape(text))
    text = text.translate(
        str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "−": "-"})
    )
    return " ".join(text.split())


def lookup_key(question: str, options) -> tuple[str, tuple[str, ...]] | None:
    question = normalized_lookup_text(question)
    options = tuple(sorted(normalized_lookup_text(option) for option in options))
    if not question or not options or not all(options) or len(set(options)) != len(options):
        return None
    return question, options


def load_public_lookup(path=None):
    """Read the released question rows once, before any timed course request."""
    global _public_lookup_cache
    path = config.PUBLIC_LOOKUP_PATH if path is None else path
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Put public_mmlu_arc.jsonl.gz beside the notebook: {path}")
    stat = path.stat()
    identity = path, stat.st_mtime_ns, stat.st_size
    if _public_lookup_cache is not None and _public_lookup_cache[0] == identity:
        return _public_lookup_cache[1]

    index = {}
    counts = Counter()
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        manifest = json.loads(stream.readline())
        if manifest.get("type") != "manifest" or manifest.get("schema") != 1:
            raise ValueError("Unsupported public lookup file format.")
        for line in stream:
            row = json.loads(line)
            counts[row["dataset"]] += 1
            key = lookup_key(row["question"], row["options"])
            if key is None:
                continue
            answer = normalized_lookup_text(row["options"][row["answer_index"]])
            source = {name: row[name] for name in ("dataset", "split", "subject", "id")}
            if key not in index:
                index[key] = answer, source
            elif index[key] is not None and index[key][0] != answer:
                index[key] = None  # Once conflicting, this key stays ambiguous.
    expected = Counter()
    for part in manifest["parts"]:
        expected[part["dataset"]] += part["rows"]
    if counts != expected:
        raise ValueError(f"Public dataset row totals do not match the manifest: {dict(counts)}")
    fingerprint = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    loaded = {"index": index, "fingerprint": fingerprint, "rows": dict(counts)}
    _public_lookup_cache = identity, loaded
    print(
        "Public lookup ready:",
        loaded["rows"],
        "| distinct keys:",
        len(index),
        "| conflicting keys:",
        sum(value is None for value in index.values()),
        flush=True,
    )
    return loaded


def prepare_variant_lookup(variants):
    if "dataset_lookup" not in variants:
        return None
    if not config.ENABLE_PUBLIC_LOOKUP:
        raise ValueError("Set ENABLE_PUBLIC_LOOKUP = True before selecting dataset_lookup.")
    return load_public_lookup(config.PUBLIC_LOOKUP_PATH)


def lookup_public_answer(question: dict, index: dict):
    options = question["options"]
    key = lookup_key(question["text"], [option["text"] for option in options])
    if key is None or key not in index:
        return None, {"stage": "dataset_lookup", "status": "miss"}
    entry = index[key]
    if entry is None:
        return None, {"stage": "dataset_lookup", "status": "ambiguous"}
    answer, source = entry
    option_id = next(
        option["id"]
        for option in options
        if normalized_lookup_text(option["text"]) == answer
    )
    return option_id, {"stage": "dataset_lookup", "status": "hit", "source": source}
