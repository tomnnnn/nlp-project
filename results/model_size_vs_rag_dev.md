# Model size vs RAG: Qwen 2B–14B on the dev set

Date: 2026-11-30 · Branch: `rag-local` · Questions: `data/eval/dev.jsonl` (300, 50 per category).
Extends [rag_end_to_end_dev.md](rag_end_to_end_dev.md) (Qwen3.5-2B and Qwen2.5-7B, all 19 setups) with
Qwen2.5-3B and Qwen2.5-14B, to see how model size and RAG interact.

## Setup

| model | as reported by vLLM | hardware | precision | code |
|---|---|---|---|---|
| Qwen3.5-2B | `Qwen/Qwen3.5-2B` | 1× L4 (Google Cloud) | bfloat16 | `f2f2cb1` |
| Qwen2.5-3B | `Qwen/Qwen2.5-3B-Instruct` | 2× T4 (Kaggle), tensor parallel 2 | float16 | `77e6a02` |
| Qwen2.5-7B | `Qwen/Qwen2.5-7B-Instruct` | 2× T4 (Kaggle), tensor parallel 2 | float16 | `f2f2cb1` |
| Qwen2.5-14B-AWQ | `Qwen/Qwen2.5-14B-Instruct-AWQ` (`quantization=auto_awq`) | 2× T4 (Kaggle), tensor parallel 2 | 4-bit weights, float16 | `77e6a02` |

14B is the assignment's limit; it only fits the hardware quantized to 4 bit (AWQ). All runs use greedy decoding,
thinking off, the same corpus/indexes (Simple English Wikipedia, 1.08M chunks) and the same prompts
(`quiz/rag/solver.py`). 3B and 14B ran the 5 key setups below (section 4 of [`notebooks/eval_solver.ipynb`](../notebooks/eval_solver.ipynb));
for 2B and 7B the same setups are taken from their full 19-setup runs.

Setups (all k = 5 passages): `vanilla` (no retrieval); `bm25` / `dense` / `hybrid` (search with question + options);
`llm-keywords(dense)` (the LLM writes 3–8 keywords, then dense search).

## Results

### Overall accuracy
| model | vanilla | bm25 k=5 | dense k=5 | hybrid k=5 | llm-keywords(dense) k=5 | RAG effect |
|---|---|---|---|---|---|---|
| Qwen3.5-2B | 0.65 | 0.72 | 0.73 | 0.73 | 0.73 | +0.07 to +0.08 |
| Qwen2.5-3B | 0.77 | 0.76 | 0.77 | 0.77 | 0.76 | -0.01 to +0.00 |
| Qwen2.5-7B | 0.79 | 0.79 | 0.81 | 0.81 | 0.84 | +0.00 to +0.05 |
| Qwen2.5-14B-AWQ | 0.87 | 0.85 | 0.86 | 0.86 | 0.84 | -0.03 to -0.01 |

### Vanilla accuracy per category (model knowledge without retrieval)
| category | Qwen3.5-2B | Qwen2.5-3B | Qwen2.5-7B | Qwen2.5-14B-AWQ |
|---|---|---|---|---|
| ancient_history | 0.68 | 0.88 | 0.92 | 0.98 |
| entertainment | 0.38 | 0.72 | 0.66 | 0.88 |
| science_nature | 0.74 | 0.82 | 0.90 | 0.94 |
| high_school_science | 0.78 | 0.78 | 0.86 | 0.82 |
| philosophy_psychology | 0.70 | 0.72 | 0.78 | 0.88 |
| university_knowledge | 0.60 | 0.68 | 0.64 | 0.70 |
| ALL | 0.65 | 0.77 | 0.79 | 0.87 |

## Findings

1. **Bigger models are clearly better**: vanilla accuracy rises from 0.65 (Qwen3.5-2B) via 0.77 (3B) and 0.79 (7B) to
   **0.87 (14B)**. The step from 7B to 14B (+8 points) is the largest single improvement in all our experiments,
   even with 4-bit weights. 14B without retrieval beats every RAG setup of the smaller models (best: 7B, 0.84).
2. **The benefit of RAG shrinks with model size and turns negative for 14B**: +7–8 points for Qwen3.5-2B, about 0 for
   3B, 0 to +5 for 7B, **−1 to −3 for 14B**. The more a model already knows, the less it gains from the passages,
   and the more irrelevant passages can mislead it.
3. **Entertainment is the one category where RAG helps every model** (3B: 0.72 → 0.76–0.84; 14B: 0.88 → 0.90–0.92).
   It is the category with the most retrievable facts and the least model knowledge (see the coverage check).
4. **RAG can hurt badly elsewhere**: university_knowledge for 3B drops from 0.68 to 0.48–0.58, philosophy_psychology
   for 14B from 0.88 to 0.78–0.82.
5. **With passages, 14B more often fails to answer with a letter** (up to 7 of 300 invalid answers with the
   LLM-written query, 0 without retrieval).
6. **14B is fast enough**: 0.5–0.7 s per question batched on 2× T4.

## Caveats: why this is not yet a verdict on RAG

- **One prompt was used for every RAG setup** (not only for the LLM-written query): passages first, then
  *"Use the passages below if they are relevant; otherwise use your own knowledge."*, then the question.
  The negative effect for strong models may be partly caused by this prompt and by always inserting k = 5 passages,
  relevant or not. Worth testing before concluding:
  - prompt variants: question before the passages; an explicit instruction to prefer own knowledge when the passages
    do not mention the options; fewer or shorter passages (k = 1–3);
  - **gating**: only add passages when the retrieval score is high, or only in categories where RAG helps
    (entertainment);
  - letting a strong model decide itself whether to search (tool calling).
- 50 questions per category: about ±7 points per category number, about ±2–3 points overall.
- 14B is 4-bit quantized; 3B/7B/14B (Qwen2.5) and 2B (Qwen3.5) are different model generations on different hardware.
- Dev set only, and a proxy for the real quiz; to be confirmed on `test.jsonl`.

## Implication

Model choice matters more than RAG: a 14B model (or Qwen3.5-9B, not tested yet) is the biggest single gain. With a
strong model, retrieval should be **selective** (e.g. only entertainment, or only when the retrieved passages are
clearly relevant) rather than always on — after testing better prompts and gating.

## Full results (the 5 setups per model)

#### Qwen3.5-2B
| setup | ancient | entert. | sci_nat | hs_sci | phil_psy | univ | **ALL** | invalid | ms/q |
|---|---|---|---|---|---|---|---|---|---|
| vanilla | 0.68 | 0.38 | 0.74 | 0.78 | 0.70 | 0.60 | **0.65** | 0 | 287 |
| bm25 k=5 | 0.82 | 0.66 | 0.76 | 0.68 | 0.78 | 0.60 | **0.72** | 0 | 85 |
| dense k=5 | 0.78 | 0.72 | 0.88 | 0.76 | 0.72 | 0.54 | **0.73** | 0 | 241 |
| hybrid k=5 | 0.84 | 0.78 | 0.80 | 0.68 | 0.70 | 0.56 | **0.73** | 0 | 256 |
| llm-keywords(dense) k=5 | 0.80 | 0.68 | 0.84 | 0.78 | 0.74 | 0.56 | **0.73** | 0 | 245 |

#### Qwen2.5-3B
| setup | ancient | entert. | sci_nat | hs_sci | phil_psy | univ | **ALL** | invalid | ms/q |
|---|---|---|---|---|---|---|---|---|---|
| vanilla | 0.88 | 0.72 | 0.82 | 0.78 | 0.72 | 0.68 | **0.77** | 0 | 480 |
| bm25 k=5 | 0.88 | 0.76 | 0.86 | 0.72 | 0.78 | 0.54 | **0.76** | 0 | 124 |
| dense k=5 | 0.86 | 0.80 | 0.94 | 0.76 | 0.76 | 0.48 | **0.77** | 0 | 287 |
| hybrid k=5 | 0.92 | 0.78 | 0.92 | 0.70 | 0.72 | 0.58 | **0.77** | 0 | 284 |
| llm-keywords(dense) k=5 | 0.92 | 0.84 | 0.84 | 0.74 | 0.70 | 0.54 | **0.76** | 0 | 285 |

#### Qwen2.5-7B
| setup | ancient | entert. | sci_nat | hs_sci | phil_psy | univ | **ALL** | invalid | ms/q |
|---|---|---|---|---|---|---|---|---|---|
| vanilla | 0.92 | 0.66 | 0.90 | 0.86 | 0.78 | 0.64 | **0.79** | 0 | 440 |
| bm25 k=5 | 0.92 | 0.76 | 0.88 | 0.82 | 0.78 | 0.60 | **0.79** | 0 | 235 |
| dense k=5 | 0.92 | 0.80 | 0.92 | 0.80 | 0.84 | 0.60 | **0.81** | 0 | 429 |
| hybrid k=5 | 0.94 | 0.76 | 0.90 | 0.86 | 0.76 | 0.62 | **0.81** | 0 | 431 |
| llm-keywords(dense) k=5 | 0.94 | 0.88 | 0.92 | 0.80 | 0.82 | 0.68 | **0.84** | 0 | 429 |

#### Qwen2.5-14B-AWQ
| setup | ancient | entert. | sci_nat | hs_sci | phil_psy | univ | **ALL** | invalid | ms/q |
|---|---|---|---|---|---|---|---|---|---|
| vanilla | 0.98 | 0.88 | 0.94 | 0.82 | 0.88 | 0.70 | **0.87** | 0 | 674 |
| bm25 k=5 | 0.92 | 0.92 | 0.94 | 0.78 | 0.78 | 0.74 | **0.85** | 1 | 488 |
| dense k=5 | 0.94 | 0.92 | 0.92 | 0.82 | 0.82 | 0.72 | **0.86** | 2 | 685 |
| hybrid k=5 | 0.98 | 0.90 | 0.92 | 0.78 | 0.80 | 0.78 | **0.86** | 2 | 682 |
| llm-keywords(dense) k=5 | 0.90 | 0.86 | 0.90 | 0.82 | 0.82 | 0.74 | **0.84** | 7 | 721 |
