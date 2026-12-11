"""From raw sources to searchable chunks.

1. A loader (e.g. load_simple_wikipedia) yields Document objects, one per article.
2. chunk_documents() splits each Document with a Chunker into Chunk objects,
   which inherit the document's title, source and tags.
3. save_chunks() / load_chunks() store chunks as JSON lines, so a retriever can
   build its index from a file instead of downloading and chunking again.

To add another source (e.g. full English Wikipedia or textbooks), write a new
load_... function that yields Documents; the rest stays the same.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Iterable, Iterator

from ..chunk import Chunker, ParagraphBoundary, SentenceBoundary, WordBoundary
from .base import Chunk, Document


def default_chunker() -> Chunker:
    """Our starting chunk settings: split by paragraph, then sentence, then word,
    pieces of at most 1000 characters, without overlap.

    No overlap on purpose: with sentence overlap, Chunker snowballs on text without
    sentence boundaries (e.g. tables split down to single words): each new chunk becomes
    "previous chunk + one word". Paragraph-sized chunks need little overlap anyway.
    """
    return Chunker(
        boundaries=[ParagraphBoundary(), SentenceBoundary(), WordBoundary()],
        max_chunk_len=1000,
    )


def load_simple_wikipedia(limit: int | None = None) -> Iterator[Document]:
    """Yield the articles of Simple English Wikipedia (about 242k) from Hugging Face.

    limit: only the first `limit` articles, for quick tests.
    """
    from datasets import load_dataset  # imported here so the module loads without `datasets`

    rows = load_dataset("wikimedia/wikipedia", "20231101.simple", split="train")
    if limit is not None:
        rows = rows.select(range(min(limit, len(rows))))
    for row in rows:
        yield Document(
            doc_id=f"simplewiki/{row['id']}",
            title=row["title"],
            text=row["text"],
            source="simplewiki",
        )


def chunk_documents(documents: Iterable[Document], chunker: Chunker,
                    min_chars: int = 50) -> Iterator[Chunk]:
    """Split each document into Chunks.

    The chunker is called once per document, so the overlap never crosses from one
    article into the next, and every chunk keeps its article's title, source and tags.
    Pieces shorter than min_chars (e.g. lone headings) carry no information and are dropped.
    """
    for doc in documents:
        n = 0
        for text in chunker.chunk([doc.text]):
            if len(text) < min_chars:
                continue
            yield Chunk(
                chunk_id=f"{doc.doc_id}#{n}",
                doc_id=doc.doc_id,
                title=doc.title,
                text=text,
                source=doc.source,
                tags=list(doc.tags),  # a copy, so chunks don't share one list
            )
            n += 1


def save_chunks(chunks: Iterable[Chunk], path: str | Path) -> int:
    """Write chunks to a .jsonl file (one chunk per line). Returns the number written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for chunk in chunks:
            record = asdict(chunk)
            record.pop("score")  # a search result, not part of the stored chunk
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            n += 1
    return n


def load_chunks(path: str | Path) -> Iterator[Chunk]:
    """Read chunks back from a .jsonl file written by save_chunks()."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            yield Chunk(**json.loads(line))


class ChunkStore:
    """Read chunk number i from a .jsonl file without loading all chunks into memory.

    On creation it notes where every line starts (a few seconds for 1M chunks);
    get(i) then jumps straight to line i. Used by retrievers that find positions
    (e.g. "row 4512 of the embedding matrix") and need the matching chunk.
    """

    def __init__(self, path: str | Path):
        import numpy as np

        self.path = Path(path)
        offsets, position = [], 0
        with open(self.path, "rb") as f:
            for line in f:
                offsets.append(position)
                position += len(line)
        self.offsets = np.array(offsets, dtype=np.int64)
        self._file = open(self.path, "rb")

    def __len__(self) -> int:
        return len(self.offsets)

    def get(self, i: int) -> Chunk:
        self._file.seek(int(self.offsets[i]))
        return Chunk(**json.loads(self._file.readline()))
