"""Wikipedia retrieval and ranking utilities.

The backends can be used on their own:

    from quiz.rag import bm25_index, bm25_search

    hits = bm25_search(bm25_index(["a document", "another document"]), "document")
"""

from .bm25 import BM25Index, terms
from .bm25 import index as bm25_index
from .bm25 import search as bm25_search
from .dense import DenseIndex, SentenceTransformerEmbedder
from .dense import index as dense_index
from .dense import search as dense_search
from .retriever import Reranker, WikipediaRetriever, chunk_article
from .types import SearchHit
from .wikipedia import Wikipedia, html_to_text, section_texts

__all__ = [
    "BM25Index",
    "DenseIndex",
    "Reranker",
    "SearchHit",
    "SentenceTransformerEmbedder",
    "Wikipedia",
    "WikipediaRetriever",
    "bm25_index",
    "bm25_search",
    "chunk_article",
    "dense_index",
    "dense_search",
    "html_to_text",
    "section_texts",
    "terms",
]
