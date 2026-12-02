"""Vector database for UH passages.

ChromaStore  - persistent ChromaDB collection using cosine distance (the default).
NumpyStore   - exact cosine search saved as .npy + .jsonl; no extra dependency, good for small corpora/tests.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np


@dataclass
class Hit:
    id: str
    text: str
    score: float                       # cosine similarity, higher is better
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"id": self.id, "text": self.text, "score": round(float(self.score), 4), "metadata": self.metadata}


class VectorStore(Protocol):
    def add(self, ids: Sequence[str], embeddings: np.ndarray, texts: Sequence[str], metadatas: Sequence[dict]) -> None: ...
    def query(self, embedding: np.ndarray, k: int) -> list[Hit]: ...
    def count(self) -> int: ...
    def reset(self) -> None: ...


def _clean_meta(m: dict) -> dict:
    """Chroma metadata values must be str, int, float or bool."""
    return {k: (v if isinstance(v, (str, int, float, bool)) else json.dumps(v)) for k, v in m.items() if v is not None}


class ChromaStore:
    def __init__(self, path: str | Path, collection: str = "uh_kb"):
        import chromadb  # lazy import
        Path(path).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(path))
        self._name = collection
        self._col = self._client.get_or_create_collection(name=collection, metadata={"hnsw:space": "cosine"})

    def add(self, ids, embeddings, texts, metadatas) -> None:
        B = 1000
        for i in range(0, len(ids), B):
            self._col.upsert(ids=list(ids[i:i + B]), embeddings=np.asarray(embeddings[i:i + B]).tolist(),
                             documents=list(texts[i:i + B]), metadatas=[_clean_meta(m) for m in metadatas[i:i + B]])

    def query(self, embedding, k: int) -> list[Hit]:
        n = min(k, self.count())
        if n == 0:
            return []
        r = self._col.query(query_embeddings=[np.asarray(embedding).tolist()], n_results=n,
                            include=["documents", "metadatas", "distances"])
        return [Hit(id=i, text=d, score=1.0 - float(dist), metadata=m or {})
                for i, d, m, dist in zip(r["ids"][0], r["documents"][0], r["metadatas"][0], r["distances"][0])]

    def count(self) -> int:
        return self._col.count()

    def reset(self) -> None:
        self._client.delete_collection(self._name)
        self._col = self._client.get_or_create_collection(name=self._name, metadata={"hnsw:space": "cosine"})


class NumpyStore:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self.ids: list[str] = []
        self.texts: list[str] = []
        self.metas: list[dict] = []
        self.vecs = np.zeros((0, 0), dtype=np.float32)
        if self.path and (self.path / "vectors.npy").exists():
            self.vecs = np.load(self.path / "vectors.npy")
            for line in (self.path / "records.jsonl").read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                self.ids.append(r["id"]); self.texts.append(r["text"]); self.metas.append(r["metadata"])

    def add(self, ids, embeddings, texts, metadatas) -> None:
        emb = np.asarray(embeddings, dtype=np.float32)
        index = {i: n for n, i in enumerate(self.ids)}
        new_rows = []
        for j, i in enumerate(ids):                   # upsert semantics
            if i in index:
                self.vecs[index[i]] = emb[j]; self.texts[index[i]] = texts[j]; self.metas[index[i]] = dict(metadatas[j])
            else:
                self.ids.append(i); self.texts.append(texts[j]); self.metas.append(dict(metadatas[j])); new_rows.append(emb[j])
        if new_rows:
            new = np.vstack(new_rows)
            self.vecs = new if self.vecs.size == 0 else np.vstack([self.vecs, new])
        self._save()

    def query(self, embedding, k: int) -> list[Hit]:
        if not self.ids:
            return []
        sims = self.vecs @ np.asarray(embedding, dtype=np.float32)
        top = np.argsort(-sims)[:k]
        return [Hit(self.ids[i], self.texts[i], float(sims[i]), self.metas[i]) for i in top]

    def count(self) -> int:
        return len(self.ids)

    def reset(self) -> None:
        self.ids, self.texts, self.metas = [], [], []
        self.vecs = np.zeros((0, 0), dtype=np.float32)
        self._save()

    def _save(self) -> None:
        if not self.path:
            return
        self.path.mkdir(parents=True, exist_ok=True)
        np.save(self.path / "vectors.npy", self.vecs)
        with (self.path / "records.jsonl").open("w", encoding="utf-8") as f:
            for i, t, m in zip(self.ids, self.texts, self.metas):
                f.write(json.dumps({"id": i, "text": t, "metadata": m}, ensure_ascii=False) + "\n")


def make_store(cfg, resolve=lambda p: p) -> VectorStore:
    if cfg.backend == "chroma":
        return ChromaStore(resolve(cfg.path), cfg.collection)
    if cfg.backend == "numpy":
        return NumpyStore(resolve(cfg.path))
    raise ValueError(f"Unknown vector DB backend: {cfg.backend!r}")
