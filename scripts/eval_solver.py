"""End-to-end evaluation: does RAG make the LLM answer better than the LLM alone?

Runs each setup on the eval questions and prints accuracy per category:

    vanilla     the LLM alone
    bm25        RAG, search BM25 with question + options
    dense       RAG, search dense with question + options
    hybrid      RAG, search BM25 + dense (rank fusion) with question + options
    llm-query   RAG, the LLM writes its own search query, then searches with each retriever in
                --llm-query-retrievers, for each query style in --query-styles
                (keywords: 3-8 keywords, suits BM25; sentence: a natural sentence, suits dense)

Each RAG setup runs for every k in --ks (passages in the prompt).
Per-question results (choice, correct, query, passages, raw output) go to a .jsonl file.

Needs a GPU and vLLM for a real model. Run from the project root:
    python scripts/eval_solver.py                                  # Qwen/Qwen3.5-2B, all setups, k = 3 5
    python scripts/eval_solver.py --setups vanilla bm25 --ks 5
    python scripts/eval_solver.py --fake --limit 20                # no GPU: a random fake LLM, to test the pipeline
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # so `import quiz` works when run as a script

from quiz.rag.solver import RAGSolver  # noqa: E402
from quiz.solver import LLMSolver  # noqa: E402
from quiz.rag.tool import SearchTool  # noqa: E402

DATA = ROOT / "data" / "eval" / "dev.jsonl"
BM25_INDEX = ROOT / "data" / "index" / "bm25_simplewiki"
DENSE_INDEX = ROOT / "data" / "index" / "dense_simplewiki"
RUNS = ROOT / "data" / "runs"
SETUPS = ["vanilla", "bm25", "dense", "hybrid", "llm-query"]


class FakeLLM:
    """Answers with a random letter and a fixed query: tests the pipeline without a GPU."""

    def with_system_prompt(self, messages):
        return messages

    def chat(self, messages, **kwargs):
        text = messages[-1]["content"]
        content = "Wikipedia" if "to find the Wikipedia passage" in text else random.choice("ABCD")
        return {"role": "assistant", "content": content}


def load_llm(args):
    if args.fake:
        return FakeLLM()
    import torch
    from quiz.backend import VLLM

    # T4 / P100 (compute capability < 8) cannot run bfloat16: use float16 there
    dtype = "half" if torch.cuda.get_device_capability(0)[0] < 8 else "auto"
    extra = {}
    if args.text_only:  # multimodal models (e.g. Qwen3.5): no images, so the vision part needs no memory
        extra["limit_mm_per_prompt"] = {"image": 0, "video": 0}
    if args.quantization:  # e.g. "fp8": about half the memory, small loss in quality
        extra["quantization"] = args.quantization
    return VLLM(args.model, temperature=0.0, max_model_len=args.max_model_len, dtype=dtype,
                tensor_parallel_size=args.tensor_parallel, gpu_memory_utilization=args.gpu_memory, **extra)


class Retrievers:
    """Loads each retriever once, on first use."""

    def __init__(self, args):
        self.args, self.cache = args, {}

    def get(self, name):
        if name not in self.cache:
            from quiz.rag.bm25 import BM25Retriever
            if name == "bm25":
                self.cache[name] = BM25Retriever.load(self.args.bm25_index)
            elif name == "dense":
                from quiz.rag.dense import DenseRetriever
                # the query embedding runs on the CPU, so it doesn't compete with vLLM for GPU memory
                self.cache[name] = DenseRetriever.load(self.args.dense_index, device="cpu")
            elif name == "hybrid":
                from quiz.rag.hybrid import HybridRetriever
                self.cache[name] = HybridRetriever([self.get("bm25"), self.get("dense")])
        return self.cache[name]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="Qwen/Qwen3.5-2B")
    parser.add_argument("--setups", nargs="+", default=SETUPS, choices=SETUPS)
    parser.add_argument("--ks", nargs="+", type=int, default=[3, 5], help="passages in the prompt (RAG setups)")
    parser.add_argument("--llm-query-retrievers", nargs="+", default=["bm25", "dense", "hybrid"],
                        choices=["bm25", "dense", "hybrid"])
    parser.add_argument("--query-styles", nargs="+", default=["keywords", "sentence"],
                        choices=["keywords", "sentence"])
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--bm25-index", type=Path, default=BM25_INDEX)
    parser.add_argument("--dense-index", type=Path, default=DENSE_INDEX)
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions")
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--tensor-parallel", type=int, default=1, help="GPUs to split the model over")
    parser.add_argument("--gpu-memory", type=float, default=0.70,
                        help="share of GPU memory vLLM may use (leave room for other processes on the GPU)")
    parser.add_argument("--text-only", action="store_true",
                        help="multimodal models: disable image/video input to save GPU memory")
    parser.add_argument("--quantization", default=None,
                        help="quantize the model when loading, e.g. fp8 (needs an L4 or newer)")
    parser.add_argument("--fake", action="store_true", help="random fake LLM, no GPU needed")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    questions = [json.loads(line) for line in open(args.data, encoding="utf-8")]
    if args.limit:
        questions = questions[:args.limit]
    answers = [q.pop("answer") for q in questions]  # the solvers never see the answer
    model_name = "fake" if args.fake else args.model
    if args.quantization:  # keep results of a quantized run apart from the full-precision run
        model_name += f"-{args.quantization}"
    out = args.out or RUNS / f"eval_solver_{model_name.split('/')[-1]}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)

    llm = load_llm(args)
    retrievers = Retrievers(args)

    runs = []  # (name, solver)
    for setup in args.setups:
        if setup == "vanilla":
            runs.append(("vanilla", lambda: LLMSolver(llm)))
            continue
        for k in args.ks:
            if setup == "llm-query":
                for retriever in args.llm_query_retrievers:
                    for style in args.query_styles:
                        name = f"llm-{style}({retriever}) k={k}"
                        runs.append((name, lambda r=retriever, s=style, k=k: RAGSolver(
                            llm, SearchTool(retrievers.get(r), k=k), query_mode="llm", query_style=s)))
            else:
                runs.append((f"{setup} k={k}", lambda s=setup, k=k: RAGSolver(llm, SearchTool(retrievers.get(s), k=k))))

    rows, timing = [], {}
    with open(out, "w", encoding="utf-8") as f:
        for name, make_solver in runs:
            solver = make_solver()
            start = time.time()
            results = solver.solve_batch(questions)
            timing[name] = (time.time() - start) / len(questions)
            for q, correct, answer in zip(questions, answers, results):
                row = {"setup": name, "model": model_name, "id": q["id"], "category": q["category"],
                       "choice": answer.option, "answer": correct, "correct": answer.option == correct,
                       "invalid": answer.option is None, "query": answer.query,
                       "chunk_ids": answer.chunk_ids, "raw_output": answer.raw_output}
                rows.append(row)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            acc = sum(r["correct"] for r in rows if r["setup"] == name) / len(questions)
            print(f"  {name:28s} accuracy {acc:.2f}  ({timing[name] * 1000:.0f} ms/question)", file=sys.stderr)

    # Table: categories as rows, setups as columns
    names = [name for name, _ in runs]
    categories = sorted({q["category"] for q in questions})
    width = max(12, max(len(n) for n in names) + 2)
    print(f"\n=== accuracy ({model_name}, {len(questions)} questions; random guessing = 0.25)")
    print(f"{'category':24s}" + "".join(f"{n:>{width}s}" for n in names))
    for category in categories + ["ALL"]:
        line = f"{category:24s}"
        for name in names:
            sel = [r for r in rows if r["setup"] == name and (category == "ALL" or r["category"] == category)]
            line += f"{sum(r['correct'] for r in sel) / len(sel):>{width}.2f}"
        print(line)
    print(f"{'invalid answers':24s}" + "".join(
        f"{sum(r['invalid'] for r in rows if r['setup'] == n):>{width}d}" for n in names))
    print(f"{'ms / question (batched)':24s}" + "".join(f"{timing[n] * 1000:>{width}.0f}" for n in names))

    if "llm-query" in args.setups:
        print("\nexample queries written by the LLM:")
        for style in args.query_styles:
            for r in [r for r in rows if r["setup"].startswith(f"llm-{style}")][:4]:
                print(f"  [{style}] {r['query']}")
    print(f"\nper-question results: {out}")


if __name__ == "__main__":
    main()
