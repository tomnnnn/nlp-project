# End-to-end evaluation: does RAG help the LLM answer?

Date: 2026-11-30 · Branch: `rag-local` (code at commit `f2f2cb1`) · Questions: `data/eval/dev.jsonl` (300, 50 per category).
Builds on the retrieval-only results in [retrieval_bm25_dense_hybrid_simplewiki.md](retrieval_bm25_dense_hybrid_simplewiki.md) and [coverage_simplewiki.md](coverage_simplewiki.md).

## Setup

| | Qwen3.5-2B | Qwen2.5-7B-Instruct |
|---|---|---|
| Model (as reported by vLLM) | `Qwen/Qwen3.5-2B` (`Qwen3_5ForConditionalGeneration`) | `Qwen/Qwen2.5-7B-Instruct` (`Qwen2ForCausalLM`) |
| Hardware | 1× NVIDIA L4 (course Google Cloud VM) | 2× Tesla T4 (Kaggle), tensor parallel = 2 |
| Precision | bfloat16 | float16 (T4 has no bfloat16) |
| Engine | vLLM 0.34, greedy decoding (temperature 0), thinking off | same |

Qwen3.5-2B does not start on Kaggle's T4s (its vLLM kernels need compute capability 8+), so each model ran on different hardware. Decoding is greedy, so the hardware should not change the answers in any meaningful way.

**Per-question results** (choice, correct, query, retrieved chunk ids, raw output): [`rag_end_to_end_dev_Qwen3.5-2B.jsonl`](rag_end_to_end_dev_Qwen3.5-2B.jsonl) (checked: reproduces every number in the Qwen3.5-2B table below). The Qwen2.5-7B file stayed on Kaggle.

**Command:** `python scripts/eval_solver.py --model <model> --setups vanilla bm25 dense hybrid llm-query --ks 3 5 --llm-query-retrievers bm25 dense hybrid` (via [`notebooks/eval_solver.ipynb`](../notebooks/eval_solver.ipynb)).

**Setups** (all retrieval over Simple English Wikipedia, 1.08M chunks; prompts and solvers in `quiz/rag/solver.py`):
- `vanilla`: the LLM sees only the question and the four options.
- `bm25 / dense / hybrid k=K`: search with question + options, put the top-K passages (cut to 600 chars, with article titles) into the prompt.
- `llm-keywords(R) / llm-sentence(R) k=K`: the LLM first writes its own search query (3–8 keywords, or one natural sentence), then retriever R is searched with it.

The model answers with one letter; "invalid" = no A–D found in the output. ms/q is the batched time per question (all 300 prompts sent to vLLM together), excluding model loading.

## Summary

| | Qwen3.5-2B | Qwen2.5-7B |
|---|---|---|
| vanilla | **0.65** | **0.79** |
| bm25 k=3 / k=5 | 0.71 / 0.72 | 0.80 / 0.79 |
| dense k=3 / k=5 | 0.73 / 0.73 | 0.81 / 0.81 |
| hybrid k=3 / k=5 | 0.72 / 0.73 | 0.83 / 0.81 |
| best LLM-written query | 0.74 (llm-keywords(hybrid) k=5) | 0.84 (llm-keywords(dense) k=5) |
| **gain from RAG** | **about +7 to +9 points** | **about +1 to +5 points** |

Per category, vanilla → best RAG setup (which setup is best differs per category):

| category | Qwen3.5-2B | Qwen2.5-7B |
|---|---|---|
| entertainment | **0.38 → 0.78** | **0.66 → 0.88** |
| ancient_history | 0.68 → 0.88 | 0.92 → 0.94 |
| science_nature | 0.74 → 0.88 | 0.90 → 0.94 |
| philosophy_psychology | 0.70 → 0.78 | 0.78 → 0.84 |
| high_school_science | 0.78 → 0.78 (BM25: 0.68–0.70) | 0.86 → 0.86 |
| university_knowledge | 0.60 → 0.60 (most setups lower) | 0.64 → 0.68 |

## Findings

1. **RAG helps, and it helps the small model much more**: Qwen3.5-2B gains about 8 points (0.65 → ~0.73), Qwen2.5-7B about 2–5 points (0.79 → 0.81–0.84). The smaller model knows less on its own, so it has more to gain from the passages.
2. **The bigger model is still better**: 7B without RAG (0.79) beats 2B with RAG (≤ 0.74). RAG closes only part of the gap between model sizes.
3. **The gain is concentrated in the fact categories**, as predicted by the retrieval and coverage checks: entertainment (+40 points for 2B, +22 for 7B), ancient_history and science_nature (2B: +14 to +20). There, with RAG, the 2B model even beats the 7B model without RAG (entertainment 0.78 vs 0.66).
4. **In the reasoning categories RAG does not help and can hurt**: for 2B, high_school_science drops from 0.78 to 0.68–0.70 with BM25, and university_knowledge is lower in most setups. Irrelevant Wikipedia text distracts a small model on calculation and understanding questions.
5. **Dense and hybrid are better than BM25** for both models (consistent with dense retrieving fewer wrong options in the retrieval evaluation).
6. **Letting the LLM write the query does not pay off clearly**: for 2B, the fixed question + options query is as good or better (e.g. BM25 0.71–0.72 vs 0.67–0.70); for 7B the best setup uses an LLM query (0.84), but within noise of hybrid k=3 (0.83). Keyword queries beat sentence queries in most cases; 7B's sentence queries sometimes just copy an answer option (e.g. *"D. using storage space efficiently."*).
7. **k = 3 vs k = 5 makes no systematic difference.**
8. **Speed is not a problem**: 0.08–0.44 s per question batched, almost no invalid answers (0–3 of 300).

**Caveats:**
- With 300 questions the uncertainty of an overall accuracy is about ±2–3 points, per category (50 questions) about ±7 points. Differences between the RAG setups (0.80–0.84 for 7B, 0.71–0.74 for 2B) are mostly within noise; the vanilla vs RAG difference for 2B and the per-category pattern are clearly larger.
- 19 setups were compared on the same dev set; picking the best one is optimistic. The chosen configuration must be confirmed on `data/eval/test.jsonl`.
- The eval set is a proxy for the real quiz (public datasets, not the quiz's own questions), see [the dev set notes](../scripts/build_eval_set.py).

## Implication

A **per-category strategy** is suggested: RAG (dense or hybrid, k = 5, question + options) for entertainment, ancient_history and science_nature, and no RAG (vanilla) for high_school_science and university_knowledge. This is possible because the category is known when a question is requested. To be confirmed on the test set.

## Full results

### Qwen3.5-2B (L4)
| setup | ancient | entert. | sci_nat | hs_sci | phil_psy | univ | **ALL** | invalid | ms/q |
|---|---|---|---|---|---|---|---|---|---|
| vanilla | 0.68 | 0.38 | 0.74 | 0.78 | 0.70 | 0.60 | **0.65** | 0 | 287 |
| bm25 k=3 | 0.88 | 0.66 | 0.72 | 0.70 | 0.76 | 0.54 | **0.71** | 0 | 77 |
| bm25 k=5 | 0.82 | 0.66 | 0.76 | 0.68 | 0.78 | 0.60 | **0.72** | 0 | 85 |
| dense k=3 | 0.78 | 0.66 | 0.86 | 0.78 | 0.70 | 0.58 | **0.73** | 0 | 232 |
| dense k=5 | 0.78 | 0.72 | 0.88 | 0.76 | 0.72 | 0.54 | **0.73** | 0 | 241 |
| hybrid k=3 | 0.80 | 0.70 | 0.82 | 0.70 | 0.74 | 0.56 | **0.72** | 0 | 249 |
| hybrid k=5 | 0.84 | 0.78 | 0.80 | 0.68 | 0.70 | 0.56 | **0.73** | 0 | 256 |
| llm-keywords(bm25) k=3 | 0.80 | 0.48 | 0.82 | 0.72 | 0.70 | 0.50 | **0.67** | 0 | 93 |
| llm-sentence(bm25) k=3 | 0.80 | 0.56 | 0.76 | 0.72 | 0.76 | 0.54 | **0.69** | 0 | 98 |
| llm-keywords(dense) k=3 | 0.80 | 0.66 | 0.76 | 0.78 | 0.74 | 0.58 | **0.72** | 0 | 234 |
| llm-sentence(dense) k=3 | 0.82 | 0.64 | 0.84 | 0.72 | 0.70 | 0.52 | **0.71** | 0 | 244 |
| llm-keywords(hybrid) k=3 | 0.80 | 0.66 | 0.82 | 0.78 | 0.72 | 0.52 | **0.72** | 0 | 252 |
| llm-sentence(hybrid) k=3 | 0.80 | 0.60 | 0.76 | 0.74 | 0.74 | 0.48 | **0.69** | 0 | 260 |
| llm-keywords(bm25) k=5 | 0.80 | 0.58 | 0.86 | 0.72 | 0.70 | 0.52 | **0.70** | 0 | 102 |
| llm-sentence(bm25) k=5 | 0.82 | 0.60 | 0.76 | 0.68 | 0.70 | 0.46 | **0.67** | 0 | 106 |
| llm-keywords(dense) k=5 | 0.80 | 0.68 | 0.84 | 0.78 | 0.74 | 0.56 | **0.73** | 0 | 245 |
| llm-sentence(dense) k=5 | 0.78 | 0.64 | 0.84 | 0.76 | 0.70 | 0.54 | **0.71** | 0 | 253 |
| llm-keywords(hybrid) k=5 | 0.82 | 0.66 | 0.84 | 0.78 | 0.78 | 0.54 | **0.74** | 0 | 258 |
| llm-sentence(hybrid) k=5 | 0.74 | 0.64 | 0.76 | 0.74 | 0.74 | 0.44 | **0.68** | 0 | 270 |

### Qwen2.5-7B-Instruct (2× T4)
| setup | ancient | entert. | sci_nat | hs_sci | phil_psy | univ | **ALL** | invalid | ms/q |
|---|---|---|---|---|---|---|---|---|---|
| vanilla | 0.92 | 0.66 | 0.90 | 0.86 | 0.78 | 0.64 | **0.79** | 0 | 440 |
| bm25 k=3 | 0.86 | 0.78 | 0.88 | 0.84 | 0.78 | 0.66 | **0.80** | 0 | 163 |
| bm25 k=5 | 0.92 | 0.76 | 0.88 | 0.82 | 0.78 | 0.60 | **0.79** | 0 | 235 |
| dense k=3 | 0.88 | 0.80 | 0.94 | 0.84 | 0.76 | 0.62 | **0.81** | 1 | 351 |
| dense k=5 | 0.92 | 0.80 | 0.92 | 0.80 | 0.84 | 0.60 | **0.81** | 0 | 429 |
| hybrid k=3 | 0.94 | 0.80 | 0.94 | 0.86 | 0.78 | 0.64 | **0.83** | 0 | 363 |
| hybrid k=5 | 0.94 | 0.76 | 0.90 | 0.86 | 0.76 | 0.62 | **0.81** | 0 | 431 |
| llm-keywords(bm25) k=3 | 0.90 | 0.82 | 0.88 | 0.86 | 0.74 | 0.62 | **0.80** | 1 | 184 |
| llm-sentence(bm25) k=3 | 0.92 | 0.80 | 0.90 | 0.82 | 0.74 | 0.64 | **0.80** | 2 | 176 |
| llm-keywords(dense) k=3 | 0.94 | 0.78 | 0.94 | 0.84 | 0.84 | 0.64 | **0.83** | 1 | 361 |
| llm-sentence(dense) k=3 | 0.92 | 0.74 | 0.90 | 0.86 | 0.84 | 0.60 | **0.81** | 1 | 365 |
| llm-keywords(hybrid) k=3 | 0.90 | 0.80 | 0.92 | 0.84 | 0.80 | 0.64 | **0.82** | 1 | 355 |
| llm-sentence(hybrid) k=3 | 0.92 | 0.80 | 0.88 | 0.84 | 0.80 | 0.68 | **0.82** | 3 | 362 |
| llm-keywords(bm25) k=5 | 0.92 | 0.84 | 0.90 | 0.86 | 0.70 | 0.60 | **0.80** | 1 | 248 |
| llm-sentence(bm25) k=5 | 0.90 | 0.78 | 0.92 | 0.86 | 0.74 | 0.60 | **0.80** | 1 | 243 |
| llm-keywords(dense) k=5 | 0.94 | 0.88 | 0.92 | 0.80 | 0.82 | 0.68 | **0.84** | 0 | 429 |
| llm-sentence(dense) k=5 | 0.92 | 0.78 | 0.90 | 0.84 | 0.84 | 0.62 | **0.82** | 1 | 432 |
| llm-keywords(hybrid) k=5 | 0.90 | 0.80 | 0.92 | 0.86 | 0.78 | 0.68 | **0.82** | 0 | 426 |
| llm-sentence(hybrid) k=5 | 0.92 | 0.78 | 0.88 | 0.86 | 0.82 | 0.62 | **0.81** | 1 | 430 |
