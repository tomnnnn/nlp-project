"""Build the local RAG corpus: download Simple English Wikipedia, split it into chunks
and save them to data/corpus/simplewiki.jsonl.

A retriever (e.g. BM25) later builds its search index from that file.

Run from the project root:
    python scripts/build_corpus.py               # all ~242k articles
    python scripts/build_corpus.py --limit 1000  # quick test on the first 1000 articles
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # so `import quiz` works when run as a script

from quiz.rag.offline import (chunk_documents, default_chunker, load_chunks,  # noqa: E402
                              load_simple_wikipedia, save_chunks)

OUT = ROOT / "data" / "corpus" / "simplewiki.jsonl"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=None, help="only the first N articles (for testing)")
    parser.add_argument("--out", type=Path, default=OUT, help="output .jsonl file")
    args = parser.parse_args()

    start = time.time()
    documents = load_simple_wikipedia(limit=args.limit)
    chunks = chunk_documents(documents, default_chunker())
    n = save_chunks(chunks, args.out)
    print(f"wrote {n} chunks to {args.out} in {time.time() - start:.0f} s")

    # A small overview, to check that the chunks look sensible
    lengths, titles = [], set()
    for chunk in load_chunks(args.out):
        lengths.append(len(chunk.text))
        titles.add(chunk.doc_id)
    print(f"articles: {len(titles)}  chunks: {len(lengths)}  chunks/article: {len(lengths) / max(1, len(titles)):.1f}")
    print(f"chunk length (chars): mean {statistics.mean(lengths):.0f}  median {statistics.median(lengths):.0f}  "
          f"max {max(lengths)}")
    print(f"file size: {args.out.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
