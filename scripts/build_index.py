"""Build the BM25 search index from the chunk corpus and save it.

Reads data/corpus/simplewiki.jsonl (made by scripts/build_corpus.py) and writes
the index to data/index/bm25_simplewiki/. Then loads it again and runs a test search.

Run from the project root:
    python scripts/build_index.py
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # so `import quiz` works when run as a script

from quiz.rag.bm25 import BM25Retriever  # noqa: E402
from quiz.rag.corpus import load_chunks  # noqa: E402

CORPUS = ROOT / "data" / "corpus" / "simplewiki.jsonl"
INDEX = ROOT / "data" / "index" / "bm25_simplewiki"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", type=Path, default=CORPUS, help="chunk corpus (.jsonl)")
    parser.add_argument("--out", type=Path, default=INDEX, help="folder for the index")
    args = parser.parse_args()

    start = time.time()
    retriever = BM25Retriever.build(load_chunks(args.corpus))
    print(f"built index over {len(retriever.bm25.corpus)} chunks in {time.time() - start:.0f} s")

    start = time.time()
    retriever.save(args.out)
    size = sum(f.stat().st_size for f in args.out.iterdir()) / 1e6
    print(f"saved to {args.out} ({size:.0f} MB) in {time.time() - start:.0f} s")

    # Load it again, the way the system will, and try one search
    start = time.time()
    retriever = BM25Retriever.load(args.out)
    print(f"loaded in {time.time() - start:.1f} s")

    query = "Who directed the film Inception?"
    start = time.time()
    results = retriever.search(query, k=3)
    print(f"\ntest search: {query!r} ({(time.time() - start) * 1000:.0f} ms)")
    for chunk in results:
        print(f"  {chunk.score:6.2f}  [{chunk.title}] {chunk.text[:100]}")


if __name__ == "__main__":
    main()
