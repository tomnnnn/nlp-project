# Coverage check: is the answer missing from Simple Wikipedia, or not found by the search?

Date: 2026-11-30 · Branch: `rag-local` · No LLM involved.
Command: `python scripts/check_coverage.py` (scans all 1,077,787 chunks directly, ~1 min on a MacBook).
Builds on [retrieval_bm25_simplewiki.md](retrieval_bm25_simplewiki.md).

## Method

Every dev question (300, 50 per category) is put into exactly one group, tested in this order:

| group | meaning | points to |
|---|---|---|
| found | BM25 (`question+options`, k = 10) retrieved a chunk containing the correct answer | – |
| in corpus, with context | not found, but the correct answer occurs in some chunk together with ≥ 2 content words of the question | a **search** problem |
| in corpus, without context | the answer only occurs in chunks unrelated to the question | unclear (often a common word) |
| not in corpus | the answer text occurs in no chunk at all | a **coverage** problem |

"Occurs" means the option text appears verbatim as whole words (case-insensitive) in a chunk's title + text. Content words: lowercase, 4+ letters, not stopwords, not part of the option. **Control:** the same "with context" check for the wrong options.

## Results

| category | found | in corpus, with context | in corpus, without context | not in corpus | control: wrong options with context |
|---|---|---|---|---|---|
| entertainment | 38 (76 %) | 1 (2 %) | 1 (2 %) | **10 (20 %)** | 55 % |
| science_nature | 33 (66 %) | 6 (12 %) | 6 (12 %) | **5 (10 %)** | 59 % |
| ancient_history | 28 (56 %) | 2 (4 %) | 3 (6 %) | **17 (34 %)** | 55 % |
| high_school_science | 4 (8 %) | 7 (14 %) | 7 (14 %) | 32 (64 %) | 20 % |
| philosophy_psychology | 9 (18 %) | 4 (8 %) | 5 (10 %) | 32 (64 %) | 13 % |
| university_knowledge | 6 (12 %) | 5 (10 %) | 5 (10 %) | 34 (68 %) | 19 % |
| **ALL** | 118 (39 %) | 25 (8 %) | 27 (9 %) | 130 (43 %) | |

Examples of "not in corpus" (fact categories):
- real gaps: *Nicolas Cage's character in "National Treasure"* → Benjamin Franklin Gates; *a TV show Gordon Ramsay did not appear in* → Auction Hunters; *the Ethiopian wolf's former name* → Simien Jackal
- format/phrasing differences: "1.2 billion USD", "107 BCE", "khipu." (with full stop), "tiny air sacs in the lungs"

## Findings

1. **In the fact categories the search finds almost everything that can be found**: only 2–12 % of the questions have the answer in the corpus without BM25 retrieving it. A better retriever alone has little room to improve there (consistent with dense/hybrid not beating BM25 for `question+options`).
2. **What is missing is missing from Simple Wikipedia**: 20 % (entertainment), 10 % (science_nature), 34 % (ancient_history). Part of this is format/phrasing (verbatim matching), so these numbers overstate the gap; but many are genuine details (character names, cast lists, figures) that full English Wikipedia contains.
3. **Many missing facts are details inside articles, not in their introductions**, so a "full Wikipedia, lead sections only" corpus would likely miss them. This favours live Wikipedia search (full articles, no local index) over a local full-Wikipedia index.
4. **For the reasoning categories the check says little**: their options are long sentences that never occur verbatim, so 64–68 % "not in corpus" mostly reflects the metric, not missing knowledge.
5. **The "with context" check is loose**: wrong options also occur with question words in 55–59 % of the cases in the fact categories (distractors are related names). Read the "search problem" column as an upper bound.

**Conclusion:** for the fact categories, a larger knowledge source (full Wikipedia, ideally live search over full articles) is the lever, not a better search method on Simple Wikipedia.
