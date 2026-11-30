"""Evaluate retrieval without an LLM: query strategy x number of chunks (k) x category.

For every question in the eval set and every query strategy, we search once with the
largest k and cut the result down to each smaller k (so extra k values cost nothing).

Metrics (all per category and k):
- correct hit: how often the correct option's text appears in the retrieved chunks
- wrong hit:   the same for the wrong options (averaged over the three of them).
               A good strategy finds the correct answer without also finding the wrong ones.
               "question+options" puts all options in the query, so it finds both more often.
- accuracy (per-option only): search once per option, pick the option whose top-k chunks
               have the highest total BM25 score. Answers questions with no LLM at all
               (random guessing = 0.25).
- ms/question: search time per question (per-option makes 4 searches).

Caveat: "appears in the chunks" is a text match. It works well for names and facts
("Christopher Nolan"), badly for long options (never verbatim in Wikipedia) and very
short ones ("4", "Red": match almost anywhere). Accuracy has no such problem.

Run from the project root:
    python scripts/eval_retrieval.py                       # BM25, dev set, all strategies, k = 1,3,5,10
    python scripts/eval_retrieval.py --retriever dense     # dense (embedding) search
    python scripts/eval_retrieval.py --retriever hybrid    # BM25 + dense with rank fusion
    python scripts/eval_retrieval.py --limit 30            # quick test on 30 questions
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
sys.path.insert(0, str(ROOT))  # so `import quiz` works when run as a script

from quiz.rag.query import STRATEGIES  # noqa: E402

DATA = ROOT / "data" / "eval" / "dev.jsonl"
BM25_INDEX = ROOT / "data" / "index" / "bm25_simplewiki"
DENSE_INDEX = ROOT / "data" / "index" / "dense_simplewiki"
RUNS = ROOT / "data" / "runs"


def make_retriever(name: str, bm25_index: Path, dense_index: Path):
    """Load the retriever to evaluate (imports inside, so BM25 runs without torch installed)."""
    if name == "bm25":
        from quiz.rag.bm25 import BM25Retriever
        return BM25Retriever.load(bm25_index)
    if name == "dense":
        from quiz.rag.dense import DenseRetriever
        return DenseRetriever.load(dense_index)
    if name == "hybrid":
        from quiz.rag.bm25 import BM25Retriever
        from quiz.rag.dense import DenseRetriever
        from quiz.rag.hybrid import HybridRetriever
        return HybridRetriever([BM25Retriever.load(bm25_index), DenseRetriever.load(dense_index)])
    raise ValueError(f"unknown retriever {name}")


def appears(option: str, chunks) -> bool:
    """True if the option's text occurs as whole words in any chunk (title or text)."""
    pattern = re.compile(rf"\b{re.escape(option.lower().strip())}\b")
    return any(pattern.search(f"{c.title} {c.text}".lower()) for c in chunks)


def evaluate(retriever, questions, strategies, ks):
    """Returns rows of results (one per question x strategy x k) and timings."""
    k_max = max(ks)
    rows, times = [], defaultdict(list)
    for n, q in enumerate(questions, 1):
        options = [o["text"] for o in q["options"]]
        wrong = [i for i in range(len(options)) if i != q["answer"]]
        for name in strategies:
            queries = STRATEGIES[name](q["text"], options)
            start = time.perf_counter()
            results = [retriever.search(query, k=k_max) for query in queries]
            times[name].append((time.perf_counter() - start) * 1000)

            for k in ks:
                row = {"id": q["id"], "category": q["category"], "strategy": name, "k": k}
                if name == "per-option":
                    # results[i] belongs to option i: each option is checked in its own search
                    found = [appears(options[i], results[i][:k]) for i in range(len(options))]
                    totals = [sum(c.score for c in results[i][:k]) for i in range(len(options))]
                    best = max(range(len(options)), key=lambda i: totals[i])
                    row["accuracy"] = float(max(totals) > 0 and best == q["answer"])
                else:
                    chunks = results[0][:k]
                    found = [appears(option, chunks) for option in options]
                    row["accuracy"] = None
                row["correct_hit"] = float(found[q["answer"]])
                row["wrong_hit"] = sum(found[i] for i in wrong) / len(wrong)
                rows.append(row)
        if n % 50 == 0:
            print(f"  {n}/{len(questions)} questions", file=sys.stderr)
    return rows, times


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else float("nan")


def print_matrix(rows, strategy, ks, categories):
    """One table: categories as rows, k as columns."""
    per_option = strategy == "per-option"
    cell = "correct / wrong hit   accuracy" if per_option else "correct / wrong hit"
    print(f"\n=== {strategy}   (cells: {cell})")
    width = 23 if per_option else 15
    print(f"{'category':24s}" + "".join(f"{'k=' + str(k):>{width}s}" for k in ks))
    for category in categories + ["ALL"]:
        line = f"{category:24s}"
        for k in ks:
            sel = [r for r in rows if r["strategy"] == strategy and r["k"] == k
                   and (category == "ALL" or r["category"] == category)]
            text = f"{mean(r['correct_hit'] for r in sel):.2f} / {mean(r['wrong_hit'] for r in sel):.2f}"
            if per_option:
                text += f"   {mean(r['accuracy'] for r in sel):.2f}"
            line += f"{text:>{width}s}"
        print(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--retriever", choices=["bm25", "dense", "hybrid"], default="bm25")
    parser.add_argument("--data", type=Path, default=DATA, help="eval questions (.jsonl)")
    parser.add_argument("--bm25-index", type=Path, default=BM25_INDEX, help="BM25 index folder")
    parser.add_argument("--dense-index", type=Path, default=DENSE_INDEX, help="dense index folder")
    parser.add_argument("--strategies", nargs="+", default=list(STRATEGIES), choices=list(STRATEGIES))
    parser.add_argument("--ks", nargs="+", type=int, default=[1, 3, 5, 10])
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions")
    parser.add_argument("--out", type=Path, default=None,
                        help="CSV with one row per question x strategy x k "
                             "(default: data/runs/eval_retrieval_<retriever>.csv)")
    args = parser.parse_args()
    args.out = args.out or RUNS / f"eval_retrieval_{args.retriever}.csv"

    questions = [json.loads(line) for line in open(args.data, encoding="utf-8")]
    if args.limit:
        questions = questions[:args.limit]
    retriever = make_retriever(args.retriever, args.bm25_index, args.dense_index)
    print(f"evaluating {args.retriever} on {len(questions)} questions from {args.data.name}", file=sys.stderr)

    rows, times = evaluate(retriever, questions, args.strategies, sorted(args.ks))

    categories = sorted({q["category"] for q in questions})
    for strategy in args.strategies:
        print_matrix(rows, strategy, sorted(args.ks), categories)

    print("\n=== speed (k = %d)" % max(args.ks))
    for strategy in args.strategies:
        print(f"{strategy:24s}{mean(times[strategy]):8.0f} ms/question")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nper-question results: {args.out}")


if __name__ == "__main__":
    main()
