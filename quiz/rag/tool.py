"""The search tool: any Retriever wrapped so that an LLM (or our own code) can call it.

A tool is a function plus a description the model can read: a name, what it does and
the arguments it takes (as a JSON schema, the format used for LLM tool calling).

Today our solvers call it themselves (fixed RAG, or with a query the LLM wrote).
Later the same object can be handed to the model as a real tool via schema(),
and the model decides itself when and what to search.

    tool = SearchTool(BM25Retriever.load("data/index/bm25_simplewiki"), k=5)
    tool("Inception film director")   # -> numbered passages as one string
"""
from __future__ import annotations

from .base import Chunk, Retriever


def format_chunks(chunks: list[Chunk], max_chars: int = 600) -> str:
    """Numbered passages, each with its article title, as the model will read them."""
    lines = []
    for i, chunk in enumerate(chunks, 1):
        text = chunk.text if len(chunk.text) <= max_chars else chunk.text[:max_chars] + " ..."
        lines.append(f"[{i}] {chunk.title}: {text}")
    return "\n".join(lines)


class SearchTool:
    name = "search_wikipedia"
    description = ("Search Wikipedia for passages about a topic. Use short, specific queries "
                   "with names and key terms, e.g. 'Inception film director'.")

    def __init__(self, retriever: Retriever, k: int = 5, max_chars: int = 600):
        self.retriever = retriever
        self.k = k                  # passages per search
        self.max_chars = max_chars  # passages are cut to this length, to keep prompts short

    @property
    def parameters(self) -> dict:
        """The arguments, as a JSON schema."""
        return {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "What to search for."}},
            "required": ["query"],
        }

    def schema(self) -> dict:
        """The tool definition in the format chat templates and LLM APIs expect for tool calling."""
        return {"type": "function",
                "function": {"name": self.name, "description": self.description, "parameters": self.parameters}}

    def search(self, query: str) -> list[Chunk]:
        """The raw search results (for logging which chunks were used)."""
        return self.retriever.search(query, k=self.k)

    def __call__(self, query: str) -> str:
        """Search and return the passages as text, ready to put into a prompt."""
        return format_chunks(self.search(query), self.max_chars)
