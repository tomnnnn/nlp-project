# Retrieval evaluation: BM25 vs dense vs hybrid on Simple English Wikipedia

Date: 2026-11-30 · Branch: `rag-local` · No LLM involved.
Run on Kaggle (Tesla T4) with [`notebooks/dense_retrieval.ipynb`](../notebooks/dense_retrieval.ipynb), whose saved outputs are the raw log of this run.
Follows [retrieval_bm25_simplewiki.md](retrieval_bm25_simplewiki.md) (same corpus, questions, strategies and metrics; see there for definitions).

## Setup

| | |
|---|---|
| Corpus | Simple English Wikipedia, 1,077,787 chunks (as in the BM25 evaluation) |
| BM25 | `bm25s`, title + text, stopwords removed, stemming |
| Dense | `BAAI/bge-small-en-v1.5` (33M parameters, 384 dimensions), title + text embedded, query prefix *"Represent this sentence for searching relevant passages: "*, cosine similarity, exact search over all chunks. Embedding all chunks took 11.6 min on a T4 (~1,650 chunks/s); index 1.2 GB |
| Hybrid | Reciprocal Rank Fusion of BM25 + dense: 50 candidates from each, score = Σ 1 / (60 + rank) |
| Questions | `data/eval/dev.jsonl`: 300 questions, 50 per category |
| Command | `python scripts/eval_retrieval.py --retriever bm25 \| dense \| hybrid` |

The BM25 numbers on Kaggle are identical to the earlier run on a MacBook (one cell differs by 0.02), so the pipeline is reproducible.

## Summary (all categories, k = 5)

| strategy | metric | BM25 | dense | hybrid |
|---|---|---|---|---|
| `question` | correct / wrong hit | 0.18 / 0.05 | **0.25** / 0.09 | **0.25** / 0.06 |
| `question+options` | correct / wrong hit | 0.35 / 0.22 | 0.33 / **0.16** | **0.36** / 0.20 |
| `per-option` | accuracy | 0.43 | 0.42 | 0.41 |
| `per-option` | accuracy at k = 1 | 0.44 | **0.46** | 0.37 |
| `question+options` | ms / question | **7** | 95 | 102 |

Test query *"Who directed the film Inception?"*: BM25's top hit is a song (*"It was directed by Hype Williams"*); dense's top hit is *"Inception is a 2010 ... movie written and directed by Christopher Nolan"*.

## Findings

1. **Dense is clearly better when searching with the question only** (correct hit 0.25 vs 0.18 at k = 5; entertainment at k = 1: 0.38 vs 0.12). This is the synonym effect: questions are phrased differently from Wikipedia ("film" vs "movie"), which BM25 cannot bridge.
2. **With the options in the query the difference disappears for finding the answer**: BM25 then gets the exact names from the options and finds the correct answer as often as dense. Dense, however, retrieves **fewer wrong options** (0.16 vs 0.22 at k = 5), i.e. less misleading context. Hybrid has the highest hit rate and lies in between on wrong hits.
3. **Hybrid is poor for `per-option` answering** (0.37 at k = 1). Expected: RRF scores depend only on ranks, so the best chunk of each of the four option searches gets almost the same score, and the options cannot be compared by it. Hybrid is for fetching context, not for choosing an answer.
4. **The category pattern does not depend on the retriever**: the fact categories (entertainment, science_nature, ancient_history) find the answer for roughly 50–70 % of the questions, the reasoning categories (high_school_science, university_knowledge, philosophy_psychology) for 5–20 %.
5. **Dense is slower but still negligible**: ~0.1 s per search (0.4 s for `per-option`) against a 30 s deadline. It does require the embedding model and ~1.7 GB of vectors in memory at run time.

**Caveat:** with 50 questions per category the uncertainty is about ±0.07 per number. Only "dense > BM25 for `question`" and "dense retrieves fewer wrong options" are clearly larger than the noise; the differences between the three retrievers for `question+options` are too small to decide.

## Implications

- For giving the LLM context, the candidates are **hybrid or dense with `question+options`, k ≈ 3–5**. Which one is best has to be decided end-to-end with the LLM.
- **Coverage remains the ceiling**: even the best setting finds the answer for only ~70 % of the fact questions. Next candidates: full English Wikipedia and live Wikipedia search.

## Full results

### BM25

**`question`** (correct / wrong hit)

| category | k=1 | k=3 | k=5 | k=10 |
|---|---|---|---|---|
| ancient_history | 0.28 / 0.03 | 0.38 / 0.05 | 0.40 / 0.07 | 0.46 / 0.13 |
| entertainment | 0.12 / 0.02 | 0.26 / 0.04 | 0.34 / 0.05 | 0.42 / 0.10 |
| high_school_science | 0.02 / 0.01 | 0.04 / 0.01 | 0.04 / 0.03 | 0.04 / 0.03 |
| philosophy_psychology | 0.04 / 0.00 | 0.04 / 0.01 | 0.04 / 0.02 | 0.04 / 0.02 |
| science_nature | 0.16 / 0.05 | 0.18 / 0.09 | 0.24 / 0.09 | 0.34 / 0.13 |
| university_knowledge | 0.00 / 0.01 | 0.00 / 0.02 | 0.02 / 0.02 | 0.06 / 0.03 |
| **ALL** | 0.10 / 0.02 | 0.15 / 0.04 | 0.18 / 0.05 | 0.23 / 0.07 |

**`question+options`** (correct / wrong hit)

| category | k=1 | k=3 | k=5 | k=10 |
|---|---|---|---|---|
| ancient_history | 0.44 / 0.19 | 0.50 / 0.31 | 0.54 / 0.35 | 0.56 / 0.39 |
| entertainment | 0.48 / 0.17 | 0.62 / 0.32 | 0.64 / 0.41 | 0.76 / 0.49 |
| high_school_science | 0.02 / 0.02 | 0.04 / 0.05 | 0.06 / 0.07 | 0.08 / 0.09 |
| philosophy_psychology | 0.10 / 0.05 | 0.16 / 0.07 | 0.16 / 0.07 | 0.18 / 0.09 |
| science_nature | 0.42 / 0.13 | 0.56 / 0.29 | 0.64 / 0.35 | 0.66 / 0.43 |
| university_knowledge | 0.04 / 0.06 | 0.04 / 0.08 | 0.06 / 0.09 | 0.12 / 0.11 |
| **ALL** | 0.25 / 0.11 | 0.32 / 0.19 | 0.35 / 0.22 | 0.39 / 0.27 |

**`per-option`** (correct / wrong hit · accuracy)

| category | k=1 | k=3 | k=5 | k=10 |
|---|---|---|---|---|
| ancient_history | 0.48 / 0.25 · 0.46 | 0.56 / 0.32 · 0.46 | 0.56 / 0.35 · 0.48 | 0.56 / 0.43 · 0.48 |
| entertainment | 0.54 / 0.29 · 0.58 | 0.64 / 0.41 · 0.54 | 0.70 / 0.45 · 0.58 | 0.74 / 0.55 · 0.54 |
| high_school_science | 0.04 / 0.03 · 0.42 | 0.10 / 0.07 · 0.40 | 0.10 / 0.07 · 0.38 | 0.14 / 0.08 · 0.34 |
| philosophy_psychology | 0.10 / 0.03 · 0.40 | 0.18 / 0.07 · 0.34 | 0.18 / 0.08 · 0.36 | 0.20 / 0.09 · 0.34 |
| science_nature | 0.46 / 0.23 · 0.48 | 0.58 / 0.39 · 0.46 | 0.62 / 0.41 · 0.46 | 0.66 / 0.51 · 0.50 |
| university_knowledge | 0.04 / 0.07 · 0.32 | 0.10 / 0.09 · 0.30 | 0.10 / 0.10 · 0.30 | 0.18 / 0.12 · 0.32 |
| **ALL** | 0.28 / 0.15 · 0.44 | 0.36 / 0.23 · 0.42 | 0.38 / 0.24 · 0.43 | 0.41 / 0.30 · 0.42 |

**Speed** (ms / question, k = 10, Kaggle CPU for the search, T4 for query embedding)

| strategy | ms |
|---|---|
| question | 6 |
| question+options | 7 |
| per-option | 24 |

### Dense (`BAAI/bge-small-en-v1.5`)

**`question`** (correct / wrong hit)

| category | k=1 | k=3 | k=5 | k=10 |
|---|---|---|---|---|
| ancient_history | 0.34 / 0.03 | 0.36 / 0.15 | 0.38 / 0.16 | 0.42 / 0.24 |
| entertainment | 0.38 / 0.04 | 0.44 / 0.08 | 0.50 / 0.13 | 0.56 / 0.17 |
| high_school_science | 0.02 / 0.01 | 0.04 / 0.02 | 0.04 / 0.03 | 0.08 / 0.03 |
| philosophy_psychology | 0.02 / 0.01 | 0.10 / 0.01 | 0.12 / 0.03 | 0.18 / 0.05 |
| science_nature | 0.28 / 0.02 | 0.36 / 0.09 | 0.42 / 0.12 | 0.50 / 0.17 |
| university_knowledge | 0.02 / 0.01 | 0.02 / 0.03 | 0.06 / 0.05 | 0.08 / 0.06 |
| **ALL** | 0.18 / 0.02 | 0.22 / 0.06 | 0.25 / 0.09 | 0.30 / 0.12 |

**`question+options`** (correct / wrong hit)

| category | k=1 | k=3 | k=5 | k=10 |
|---|---|---|---|---|
| ancient_history | 0.38 / 0.09 | 0.42 / 0.21 | 0.44 / 0.26 | 0.48 / 0.33 |
| entertainment | 0.44 / 0.11 | 0.54 / 0.26 | 0.56 / 0.29 | 0.60 / 0.41 |
| high_school_science | 0.02 / 0.03 | 0.04 / 0.04 | 0.10 / 0.04 | 0.14 / 0.05 |
| philosophy_psychology | 0.14 / 0.02 | 0.20 / 0.05 | 0.20 / 0.06 | 0.20 / 0.07 |
| science_nature | 0.40 / 0.07 | 0.52 / 0.15 | 0.58 / 0.22 | 0.66 / 0.31 |
| university_knowledge | 0.04 / 0.02 | 0.08 / 0.08 | 0.08 / 0.11 | 0.10 / 0.11 |
| **ALL** | 0.24 / 0.06 | 0.30 / 0.13 | 0.33 / 0.16 | 0.36 / 0.21 |

**`per-option`** (correct / wrong hit · accuracy)

| category | k=1 | k=3 | k=5 | k=10 |
|---|---|---|---|---|
| ancient_history | 0.44 / 0.22 · 0.44 | 0.48 / 0.29 · 0.46 | 0.48 / 0.34 · 0.50 | 0.54 / 0.43 · 0.44 |
| entertainment | 0.52 / 0.32 · 0.52 | 0.62 / 0.50 · 0.44 | 0.64 / 0.53 · 0.36 | 0.70 / 0.59 · 0.36 |
| high_school_science | 0.04 / 0.04 · 0.44 | 0.08 / 0.06 · 0.40 | 0.10 / 0.07 · 0.40 | 0.12 / 0.07 · 0.44 |
| philosophy_psychology | 0.16 / 0.06 · 0.46 | 0.18 / 0.09 · 0.52 | 0.22 / 0.09 · 0.44 | 0.22 / 0.10 · 0.42 |
| science_nature | 0.54 / 0.21 · 0.64 | 0.62 / 0.35 · 0.58 | 0.70 / 0.44 · 0.54 | 0.70 / 0.47 · 0.56 |
| university_knowledge | 0.08 / 0.03 · 0.28 | 0.10 / 0.09 · 0.20 | 0.14 / 0.12 · 0.26 | 0.14 / 0.14 · 0.28 |
| **ALL** | 0.30 / 0.15 · 0.46 | 0.35 / 0.23 · 0.43 | 0.38 / 0.27 · 0.42 | 0.40 / 0.30 · 0.42 |

**Speed** (ms / question, k = 10, Kaggle CPU for the search, T4 for query embedding)

| strategy | ms |
|---|---|
| question | 95 |
| question+options | 95 |
| per-option | 378 |

### Hybrid (BM25 + dense, RRF)

**`question`** (correct / wrong hit)

| category | k=1 | k=3 | k=5 | k=10 |
|---|---|---|---|---|
| ancient_history | 0.32 / 0.05 | 0.38 / 0.06 | 0.42 / 0.09 | 0.46 / 0.15 |
| entertainment | 0.28 / 0.03 | 0.44 / 0.06 | 0.50 / 0.11 | 0.54 / 0.17 |
| high_school_science | 0.02 / 0.01 | 0.04 / 0.02 | 0.04 / 0.02 | 0.04 / 0.03 |
| philosophy_psychology | 0.02 / 0.01 | 0.06 / 0.01 | 0.10 / 0.02 | 0.12 / 0.02 |
| science_nature | 0.20 / 0.05 | 0.36 / 0.11 | 0.40 / 0.11 | 0.46 / 0.15 |
| university_knowledge | 0.00 / 0.01 | 0.00 / 0.02 | 0.06 / 0.03 | 0.08 / 0.06 |
| **ALL** | 0.14 / 0.03 | 0.21 / 0.05 | 0.25 / 0.06 | 0.28 / 0.10 |

**`question+options`** (correct / wrong hit)

| category | k=1 | k=3 | k=5 | k=10 |
|---|---|---|---|---|
| ancient_history | 0.42 / 0.15 | 0.52 / 0.24 | 0.52 / 0.28 | 0.56 / 0.36 |
| entertainment | 0.52 / 0.13 | 0.64 / 0.26 | 0.66 / 0.38 | 0.72 / 0.51 |
| high_school_science | 0.02 / 0.02 | 0.04 / 0.04 | 0.08 / 0.05 | 0.12 / 0.07 |
| philosophy_psychology | 0.12 / 0.05 | 0.20 / 0.05 | 0.20 / 0.07 | 0.20 / 0.08 |
| science_nature | 0.40 / 0.12 | 0.58 / 0.25 | 0.62 / 0.31 | 0.68 / 0.40 |
| university_knowledge | 0.04 / 0.05 | 0.04 / 0.07 | 0.10 / 0.11 | 0.16 / 0.14 |
| **ALL** | 0.25 / 0.09 | 0.34 / 0.15 | 0.36 / 0.20 | 0.41 / 0.26 |

**`per-option`** (correct / wrong hit · accuracy)

| category | k=1 | k=3 | k=5 | k=10 |
|---|---|---|---|---|
| ancient_history | 0.48 / 0.23 · 0.30 | 0.56 / 0.31 · 0.32 | 0.56 / 0.37 · 0.42 | 0.56 / 0.42 · 0.46 |
| entertainment | 0.60 / 0.35 · 0.52 | 0.66 / 0.47 · 0.46 | 0.70 / 0.49 · 0.38 | 0.70 / 0.57 · 0.30 |
| high_school_science | 0.02 / 0.03 · 0.32 | 0.08 / 0.07 · 0.30 | 0.12 / 0.09 · 0.36 | 0.16 / 0.10 · 0.28 |
| philosophy_psychology | 0.18 / 0.06 · 0.36 | 0.20 / 0.09 · 0.36 | 0.20 / 0.10 · 0.40 | 0.20 / 0.11 · 0.36 |
| science_nature | 0.52 / 0.27 · 0.38 | 0.60 / 0.39 · 0.48 | 0.66 / 0.44 · 0.52 | 0.70 / 0.51 · 0.50 |
| university_knowledge | 0.06 / 0.06 · 0.32 | 0.10 / 0.07 · 0.34 | 0.16 / 0.10 · 0.36 | 0.16 / 0.15 · 0.32 |
| **ALL** | 0.31 / 0.17 · 0.37 | 0.37 / 0.23 · 0.38 | 0.40 / 0.26 · 0.41 | 0.41 / 0.31 · 0.37 |

**Speed** (ms / question, k = 10, Kaggle CPU for the search, T4 for query embedding)

| strategy | ms |
|---|---|
| question | 103 |
| question+options | 102 |
| per-option | 403 |
