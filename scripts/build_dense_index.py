"""Build the dense (embedding) index from the chunk corpus and save it.

Embeds every chunk of data/corpus/simplewiki.jsonl with an embedding model and writes
the index to data/index/dense_simplewiki/. Needs a GPU for the full corpus (a few
minutes on a T4/L4; about an hour on a laptop CPU). Then runs a test search.

Run from the project root:
    python scripts/build_dense_index.py                  # all chunks
    python scripts/build_dense_index.py --limit 5000     # quick test on the first 5000 chunks
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # so `import quiz` works when run as a script

from quiz.rag.offline import DenseRetriever  # noqa: E402
from quiz.rag.offline.dense import DEFAULT_MODEL  # noqa: E402

CORPUS = ROOT / "data" / "corpus" / "simplewiki.jsonl"
INDEX = ROOT / "data" / "index" / "dense_simplewiki"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", type=Path, default=CORPUS, help="chunk corpus (.jsonl)")
    parser.add_argument("--out", type=Path, default=INDEX, help="folder for the index")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="sentence-transformers model")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--limit", type=int, default=None, help="only the first N chunks (for testing)")
    args = parser.parse_args()

    start = time.time()
    retriever = DenseRetriever.build(args.corpus, args.out, model_name=args.model,
                                     batch_size=args.batch_size, limit=args.limit)
    print(f"built dense index ({retriever.meta['n_chunks']} chunks, {args.model}, "
          f"device {retriever.model.device}) in {(time.time() - start) / 60:.1f} min")
    size = sum(f.stat().st_size for f in args.out.iterdir()) / 1e6
    print(f"saved to {args.out} ({size:.0f} MB)")

    query = "Who directed the film Inception?"
    start = time.time()
    results = retriever.search(query, k=3)
    print(f"\ntest search: {query!r} ({(time.time() - start) * 1000:.0f} ms)")
    for chunk in results:
        print(f"  {chunk.score:6.3f}  [{chunk.title}] {chunk.text[:100]}")


if __name__ == "__main__":
    main()
