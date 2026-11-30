# Retrieval evaluation: BM25 on Simple English Wikipedia

Date: 2026-11-30 · Branch: `rag-local` · No LLM involved.

## Setup

| | |
|---|---|
| Corpus | Simple English Wikipedia (`wikimedia/wikipedia`, `20231101.simple`): 241,648 articles → 1,077,787 chunks |
| Chunking | paragraph → sentence → word, max 1000 chars, no overlap, chunks < 50 chars dropped (median 120 chars) |
| Retriever | BM25 (`bm25s`, k1=1.5, b=0.75), indexed text = `title. text`, English stopwords removed, Snowball stemming |
| Questions | `data/eval/dev.jsonl`: 300 questions, 50 per category |
| Command | `python scripts/eval_retrieval.py` |
| Per-question results | [`retrieval_bm25_simplewiki_dev.csv`](retrieval_bm25_simplewiki_dev.csv) (question × strategy × k) |

**Query strategies** (`quiz/rag/query.py`):
- `question`: the question only
- `question+options`: the question followed by all four options, one search
- `per-option`: one search per option (question + option)

**Metrics:**
- *correct hit*: share of questions where the correct option's text appears in the top-k chunks
- *wrong hit*: the same for the wrong options (averaged over the three)
- *accuracy* (per-option only): pick the option whose top-k chunks have the highest total BM25 score; random guessing = 0.25

## Results

### `question` (correct / wrong hit)
| category | k=1 | k=3 | k=5 | k=10 |
|---|---|---|---|---|
| ancient_history | 0.28 / 0.03 | 0.38 / 0.05 | 0.40 / 0.07 | 0.46 / 0.13 |
| entertainment | 0.12 / 0.02 | 0.26 / 0.04 | 0.34 / 0.05 | 0.42 / 0.10 |
| high_school_science | 0.02 / 0.01 | 0.04 / 0.01 | 0.04 / 0.03 | 0.04 / 0.03 |
| philosophy_psychology | 0.04 / 0.00 | 0.04 / 0.01 | 0.04 / 0.02 | 0.04 / 0.02 |
| science_nature | 0.16 / 0.05 | 0.18 / 0.09 | 0.24 / 0.09 | 0.34 / 0.13 |
| university_knowledge | 0.00 / 0.01 | 0.00 / 0.02 | 0.02 / 0.02 | 0.06 / 0.03 |
| **ALL** | 0.10 / 0.02 | 0.15 / 0.04 | 0.18 / 0.05 | 0.23 / 0.07 |

### `question+options` (correct / wrong hit)
| category | k=1 | k=3 | k=5 | k=10 |
|---|---|---|---|---|
| ancient_history | 0.44 / 0.19 | 0.50 / 0.31 | 0.54 / 0.35 | 0.56 / 0.39 |
| entertainment | 0.48 / 0.17 | 0.62 / 0.32 | 0.64 / 0.41 | 0.76 / 0.49 |
| high_school_science | 0.02 / 0.02 | 0.04 / 0.05 | 0.06 / 0.07 | 0.08 / 0.09 |
| philosophy_psychology | 0.10 / 0.05 | 0.16 / 0.07 | 0.16 / 0.07 | 0.18 / 0.09 |
| science_nature | 0.42 / 0.13 | 0.56 / 0.29 | 0.64 / 0.35 | 0.66 / 0.43 |
| university_knowledge | 0.04 / 0.06 | 0.04 / 0.08 | 0.06 / 0.09 | 0.12 / 0.11 |
| **ALL** | 0.25 / 0.11 | 0.32 / 0.19 | 0.35 / 0.22 | 0.39 / 0.27 |

### `per-option` (correct / wrong hit · accuracy)
| category | k=1 | k=3 | k=5 | k=10 |
|---|---|---|---|---|
| ancient_history | 0.48 / 0.25 · 0.46 | 0.56 / 0.32 · 0.46 | 0.56 / 0.35 · 0.48 | 0.56 / 0.43 · 0.48 |
| entertainment | 0.54 / 0.29 · 0.58 | 0.64 / 0.41 · 0.54 | 0.70 / 0.45 · 0.58 | 0.74 / 0.55 · 0.54 |
| high_school_science | 0.04 / 0.03 · 0.42 | 0.10 / 0.07 · 0.40 | 0.10 / 0.07 · 0.38 | 0.14 / 0.08 · 0.34 |
| philosophy_psychology | 0.10 / 0.03 · 0.40 | 0.18 / 0.07 · 0.34 | 0.18 / 0.08 · 0.36 | 0.20 / 0.09 · 0.34 |
| science_nature | 0.46 / 0.21 · 0.48 | 0.58 / 0.39 · 0.46 | 0.62 / 0.41 · 0.46 | 0.66 / 0.51 · 0.50 |
| university_knowledge | 0.04 / 0.07 · 0.32 | 0.10 / 0.09 · 0.30 | 0.10 / 0.10 · 0.30 | 0.18 / 0.12 · 0.32 |
| **ALL** | 0.28 / 0.15 · 0.44 | 0.36 / 0.23 · 0.42 | 0.38 / 0.24 · 0.43 | 0.41 / 0.30 · 0.42 |

### Speed (k = 10, on a MacBook)
| strategy | ms / question |
|---|---|
| question | 10 |
| question+options | 8 |
| per-option | 20 |

## Findings

1. **Retrieval helps in the fact categories only.** With `question+options`, k=10, the correct answer is found for 0.76 (entertainment), 0.66 (science_nature) and 0.56 (ancient_history) of the questions, but only 0.08–0.18 in high_school_science, university_knowledge and philosophy_psychology. The first three are "built from Wikipedia articles"; the last three are mostly reasoning and understanding, where the answer is rarely written verbatim in a text (the text-match metric is also weakest there, because their options are long).
2. **`question+options` is the best strategy for giving an LLM context.** It finds the correct answer twice as often as `question` (0.35 vs 0.18 at k=5) while keeping a clear gap to the wrong options (0.22). `question` is precise (few wrong hits) but rarely finds the answer.
3. **Retrieval alone answers 0.44 of the questions** (`per-option`, k=1) against 0.25 for random guessing, and 0.58 in entertainment. This is a no-LLM baseline the LLM should beat.
4. **More chunks find the answer more often, but the wrong options grow faster** (`question+options`: 0.25 / 0.11 at k=1 → 0.39 / 0.27 at k=10). k ≈ 3–5 looks like a reasonable choice for the prompt; to be confirmed with the LLM.
5. **Speed is not an issue**: ≤ 20 ms per question, far below the 30 s deadline.
6. **Coverage is the main limit.** Even in the best case the answer is not in the top 10 for 24 % (entertainment) to 44 % (ancient_history) of the fact questions: either Simple Wikipedia lacks the information or BM25 misses it (e.g. the query says "film", Simple Wikipedia says "movie"). Candidates: dense / hybrid retrieval, full English Wikipedia, live Wikipedia search.

**Caveat:** 50 questions per category gives an uncertainty of about ±0.07 per number. Differences below ~0.1 (e.g. between k=3 and k=5) are not reliable; the differences between categories and between `question` and `question+options` are.

## Observed issues
- Vocabulary mismatch: "film" vs "movie" (BM25 has no notion of synonyms).
- Noise from "External links" sections (e.g. *"NolanFans.com Fansite and community for Christopher Nolan"*).
- Small chunks (median 120 chars), because the Chunker does not merge short paragraphs.
