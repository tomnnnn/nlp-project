"""Coverage check: is the answer missing from the corpus, or does the search just not find it?

For every question we scan all chunks directly for the text of each option (no search
engine involved) and put the question into one of four groups:

- found:            BM25 (question+options, k=10) already retrieved the correct answer
- in corpus, with context:    not found, but the correct answer occurs in a chunk together
                              with words from the question   -> a SEARCH problem
- in corpus, without context: the answer only occurs in unrelated chunks (often a common word)
- not in corpus:    the answer text occurs nowhere          -> a COVERAGE problem
                                                               (a bigger corpus could help)

As a control, the same "with context" check is done for the wrong options: if they reach
similar rates, the check is too loose to mean much for that category.

"With context" = the chunk (title + text) contains the option and at least two of the
question's content words (lowercase, 4+ letters, not stopwords, not part of the option).

Uses the per-question BM25 results from scripts/eval_retrieval.py.

Run from the project root:
    python scripts/check_coverage.py
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "eval" / "dev.jsonl"
CORPUS = ROOT / "data" / "corpus" / "simplewiki.jsonl"
BM25_RESULTS = ROOT / "results" / "retrieval_bm25_simplewiki_dev.csv"
WORD = re.compile(r"\w+")


def stopwords() -> set[str]:
    from bm25s.stopwords import STOPWORDS_EN
    return set(STOPWORDS_EN)


def content_words(text: str, exclude: str, stop: set[str]) -> set[str]:
    excluded = set(WORD.findall(exclude.lower()))
    return {w for w in WORD.findall(text.lower()) if len(w) >= 4 and w not in stop and w not in excluded}


def occurs(phrase: str, text: str) -> bool:
    """phrase occurs in text as whole words (text and phrase already lowercase)."""
    start = text.find(phrase)
    while start != -1:
        end = start + len(phrase)
        before = text[start - 1] if start > 0 else " "
        after = text[end] if end < len(text) else " "
        if not (before.isalnum() or before == "_") and not (after.isalnum() or after == "_"):
            return True
        start = text.find(phrase, start + 1)
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument("--bm25-results", type=Path, default=BM25_RESULTS)
    parser.add_argument("--examples", type=int, default=3, help="example questions to print per group")
    args = parser.parse_args()

    questions = [json.loads(line) for line in open(args.data, encoding="utf-8")]
    found = {row["id"] for row in csv.DictReader(open(args.bm25_results))
             if row["strategy"] == "question+options" and row["k"] == "10" and row["correct_hit"] == "1.0"}
    stop = stopwords()

    # Every (question, option) pair we look for, indexed by the option's first word,
    # so each chunk only checks the options whose first word it actually contains
    by_first_word = defaultdict(list)
    for qi, q in enumerate(questions):
        for oi, option in enumerate(o["text"] for o in q["options"]):
            phrase = option.lower().strip()
            words = WORD.findall(phrase)
            if not words:
                continue
            context = content_words(q["text"], option, stop)
            by_first_word[words[0]].append((qi, oi, phrase, context))

    anywhere = defaultdict(bool)      # (qi, oi) -> occurs in some chunk
    with_context = defaultdict(bool)  # (qi, oi) -> occurs in a chunk with >= 2 question words
    start = time.time()
    with open(args.corpus, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            chunk = json.loads(line)
            text = f"{chunk['title']} {chunk['text']}".lower()
            words = set(WORD.findall(text))
            for word in words & by_first_word.keys():
                for qi, oi, phrase, context in by_first_word[word]:
                    if with_context[qi, oi] or not occurs(phrase, text):
                        continue
                    anywhere[qi, oi] = True
                    if len(context & words) >= min(2, len(context)):
                        with_context[qi, oi] = True
            if n % 200_000 == 0:
                print(f"  scanned {n} chunks ({time.time() - start:.0f} s)", file=sys.stderr)

    # Group every question by what happened to its correct answer
    groups = defaultdict(lambda: defaultdict(list))  # category -> group -> questions
    control = defaultdict(list)                       # category -> wrong options "with context" (0/1)
    for qi, q in enumerate(questions):
        a = q["answer"]
        if q["id"] in found:
            group = "found"
        elif with_context[qi, a]:
            group = "in corpus, with context"
        elif anywhere[qi, a]:
            group = "in corpus, without context"
        else:
            group = "not in corpus"
        groups[q["category"]][group].append(q)
        control[q["category"]] += [with_context[qi, oi] for oi in range(len(q["options"])) if oi != a]

    names = ["found", "in corpus, with context", "in corpus, without context", "not in corpus"]
    print(f"\n{'category':24s}" + "".join(f"{n:>28s}" for n in names) + f"{'control: wrong w/ context':>28s}")
    totals = defaultdict(int)
    for category in sorted(groups):
        total = sum(len(v) for v in groups[category].values())
        line = f"{category:24s}"
        for name in names:
            k = len(groups[category][name])
            totals[name] += k
            line += f"{k:>18d} ({k / total:4.0%})  "
        wrong = control[category]
        line += f"{sum(wrong) / len(wrong):>22.0%}"
        print(line)
    total = sum(totals.values())
    print(f"{'ALL':24s}" + "".join(f"{totals[n]:>18d} ({totals[n] / total:4.0%})  " for n in names))

    print("\n=== examples (fact categories)")
    for category in ["entertainment", "science_nature", "ancient_history"]:
        for name in names[1:]:
            for q in groups[category][name][:args.examples]:
                print(f"[{category} | {name}] {q['text'][:90]}  ->  {q['options'][q['answer']]['text']}")
    print(f"\nscanned the corpus in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
