"""The RAG solver: search first, put the passages into the prompt, then ask the LLM.

The search query is either fixed (question + options) or written by the LLM itself.
The shared parts (Answer, Solver, prompts, parsing, chat_batch, the vanilla LLMSolver)
live in quiz.solver.
"""
from __future__ import annotations

import re

from ..solver import Answer, Solver, answer_messages, chat_batch, format_question, parse_letter, strip_thinking
from .query import question_with_options
from .tool import SearchTool, format_chunks

# How the LLM should write its own search query. Keywords suit BM25 (exact word matching);
# a natural sentence suits dense search (embedding models are trained on real questions).
QUERY_PROMPTS = {
    "keywords": ("Write a short search query (3 to 8 keywords) to find the Wikipedia passage that "
                 "answers this question. Use the most specific names and terms. "
                 "Reply with the query only."),
    "sentence": ("Write one short, natural search sentence or question (at most 20 words) to find the "
                 "Wikipedia passage that answers this question. Mention the most specific names and terms. "
                 "Reply with the sentence only."),
}


def query_messages(question: dict, style: str = "keywords") -> list[dict]:
    """The chat messages that ask the LLM to write a search query in the given style."""
    return [{"role": "user", "content": f"{QUERY_PROMPTS[style]}\n\n{format_question(question)}"}]


def clean_query(text: str) -> str:
    """First line of the model's output, without quotes or a 'Query:' prefix, at most 200 chars."""
    lines = strip_thinking(text).splitlines() or [""]
    line = re.sub(r"^(search )?query:\s*", "", lines[0].strip(), flags=re.IGNORECASE)
    return line.strip("\"' ")[:200]


class RAGSolver(Solver):
    """Search first, then answer with the passages in the prompt.

    query_mode:
      "question+options": search with the question followed by all options (best in our
                          retrieval evaluation)
      "llm":              the LLM first writes its own search query (the step a tool-calling
                          agent would take), then we search with it
    query_style (only for "llm"): "keywords" or "sentence", see QUERY_PROMPTS
    """

    def __init__(self, llm, tool: SearchTool, query_mode: str = "question+options",
                 query_style: str = "keywords"):
        if query_mode not in ("question+options", "llm"):
            raise ValueError(f"unknown query_mode {query_mode}")
        if query_style not in QUERY_PROMPTS:
            raise ValueError(f"unknown query_style {query_style}")
        self.llm = llm
        self.tool = tool
        self.query_mode = query_mode
        self.query_style = query_style

    def make_queries(self, questions: list[dict]) -> list[str]:
        if self.query_mode == "llm":
            outputs = chat_batch(self.llm, [query_messages(q, self.query_style) for q in questions],
                                 max_tokens=48)
            return [clean_query(out) or q["text"] for out, q in zip(outputs, questions)]
        return [question_with_options(q["text"], [o["text"] for o in q["options"]])[0] for q in questions]

    def solve_batch(self, questions: list[dict]) -> list[Answer]:
        queries = self.make_queries(questions)
        results = [self.tool.search(query) for query in queries]
        contexts = [format_chunks(chunks, self.tool.max_chars) for chunks in results]
        outputs = chat_batch(self.llm, [answer_messages(q, c) for q, c in zip(questions, contexts)],
                             max_tokens=5)
        return [Answer(parse_letter(out), raw_output=out, query=query, chunk_ids=[c.chunk_id for c in chunks])
                for out, query, chunks in zip(outputs, queries, results)]
