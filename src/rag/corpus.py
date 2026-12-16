import json
from dataclasses import asdict
from pathlib import Path
from typing import Iterable, Iterator

from .base import Chunk, Document
from .chunk import Chunker, ParagraphBoundary, SentenceBoundary, WordBoundary


def default_chunker() -> Chunker:
    """Return the default paragraph/sentence/word chunker."""
    return Chunker(
        boundaries=[ParagraphBoundary(), SentenceBoundary(), WordBoundary()],
        max_chunk_len=1000,
    )


def load_simple_wikipedia(limit: int | None = None) -> Iterator[Document]:
    """Yield Simple English Wikipedia articles, optionally capped at limit."""
    from datasets import load_dataset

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
    """Split documents into chunks, dropping pieces shorter than min_chars."""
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
                tags=list(doc.tags),
            )
            n += 1


def save_chunks(chunks: Iterable[Chunk], path: str | Path) -> int:
    """Write chunks to JSONL and return the number written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for chunk in chunks:
            record = asdict(chunk)
            record.pop("score")
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            n += 1
    return n


def load_chunks(path: str | Path) -> Iterator[Chunk]:
    """Yield chunks from a JSONL file written by save_chunks()."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            yield Chunk(**json.loads(line))


class ChunkStore:
    """Random access to line i of a JSONL chunk file."""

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
