import json
import shutil
import time
from pathlib import Path

import numpy as np

from .base import Chunk, Retriever
from .corpus import ChunkStore, load_chunks

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIXES = {
    "BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "BAAI/bge-base-en-v1.5": "Represent this sentence for searching relevant passages: ",
}


def _passage_text(chunk: Chunk) -> str:
    return f"{chunk.title}. {chunk.text}"


def _load_model(model_name: str, device: str | None = None):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device=device)
    if model.device.type == "cuda":
        model.half()
    return model


class DenseRetriever(Retriever):
    def __init__(self, model, embeddings: np.ndarray, store: ChunkStore, meta: dict,
                 tag_positions: dict[str, list[int]]):
        self.model = model
        self.embeddings = embeddings
        self.store = store
        self.meta = meta
        self.tag_positions = tag_positions

    @classmethod
    def build(cls, corpus: str | Path, folder: str | Path, model_name: str = DEFAULT_MODEL,
              batch_size: int = 256, block_size: int = 100_000, device: str | None = None,
              limit: int | None = None) -> "DenseRetriever":
        """Embed corpus chunks in blocks and save the index to folder."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        model = _load_model(model_name, device)
        dim = model.get_sentence_embedding_dimension()

        chunks_path = folder / "chunks.jsonl"
        if limit is None:
            shutil.copyfile(corpus, chunks_path)
        else:
            with open(corpus, encoding="utf-8") as src, open(chunks_path, "w", encoding="utf-8") as dst:
                for i, line in enumerate(src):
                    if i >= limit:
                        break
                    dst.write(line)
        with open(chunks_path, encoding="utf-8") as f:
            n = sum(1 for _ in f)

        embeddings = np.lib.format.open_memmap(folder / "embeddings.npy", mode="w+",
                                               dtype=np.float16, shape=(n, dim))
        tag_positions: dict[str, list[int]] = {}
        texts, start, t0 = [], 0, time.time()
        for i, chunk in enumerate(load_chunks(chunks_path)):
            texts.append(_passage_text(chunk))
            for tag in chunk.tags:
                tag_positions.setdefault(tag, []).append(i)
            if len(texts) == block_size or i == n - 1:
                vectors = model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                       convert_to_numpy=True, show_progress_bar=False)
                embeddings[start:start + len(texts)] = vectors.astype(np.float16)
                start += len(texts)
                texts = []
                rate = start / (time.time() - t0)
                print(f"  embedded {start}/{n} chunks ({rate:.0f}/s, ~{(n - start) / rate / 60:.1f} min left)")
        embeddings.flush()

        meta = {"model": model_name, "query_prefix": QUERY_PREFIXES.get(model_name, ""),
                "dim": dim, "n_chunks": n}
        (folder / "meta.json").write_text(json.dumps(meta, indent=2))
        (folder / "tags.json").write_text(json.dumps(tag_positions))
        return cls.load(folder, model=model)

    @classmethod
    def load(cls, folder: str | Path, model=None, device: str | None = None) -> "DenseRetriever":
        """Load a saved dense index into memory."""
        folder = Path(folder)
        meta = json.loads((folder / "meta.json").read_text())
        embeddings = np.load(folder / "embeddings.npy").astype(np.float32)
        tags_path = folder / "tags.json"
        tag_positions = json.loads(tags_path.read_text()) if tags_path.exists() else {}
        if model is None:
            model = _load_model(meta["model"], device)
        return cls(model, embeddings, ChunkStore(folder / "chunks.jsonl"), meta, tag_positions)

    def search(self, query: str, k: int = 5, tags: list[str] | None = None) -> list[Chunk]:
        """Return the k chunks most similar to the query by cosine similarity."""
        vector = self.model.encode([self.meta["query_prefix"] + query], normalize_embeddings=True,
                                   convert_to_numpy=True, show_progress_bar=False)[0].astype(np.float32)
        scores = self.embeddings @ vector
        if tags:
            allowed = np.zeros(len(scores), dtype=bool)
            for tag in tags:
                allowed[self.tag_positions.get(tag, [])] = True
            scores = np.where(allowed, scores, -np.inf)
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        results = []
        for i in top:
            if not np.isfinite(scores[i]):
                break
            chunk = self.store.get(int(i))
            chunk.score = float(scores[i])
            results.append(chunk)
        return results
