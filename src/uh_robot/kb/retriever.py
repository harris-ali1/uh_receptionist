"""Index building and retrieval over the UH knowledge base."""
from __future__ import annotations

from typing import Sequence

from .bm25 import BM25
from .embed import Embedder
from .vectordb import Hit, VectorStore


def build_index(chunks: Sequence[dict], embedder: Embedder, store: VectorStore, reset: bool = True) -> int:
    """Embed every passage and upsert it into the vector database with its source metadata."""
    if reset:
        store.reset()
    texts = [c["text"] for c in chunks]
    vecs = embedder.embed_documents(texts)
    metas = [{"url": c.get("url", ""), "title": c.get("title", ""), "fetched_at": c.get("fetched_at", "")}
             for c in chunks]
    store.add([c["id"] for c in chunks], vecs, texts, metas)
    return store.count()


class DenseRetriever:
    """Embeds the question and returns the top-k passages by cosine similarity from the vector database."""

    def __init__(self, embedder: Embedder, store: VectorStore, top_k: int = 5):
        self.embedder, self.store, self.top_k = embedder, store, top_k

    def retrieve(self, query: str, k: int | None = None) -> list[Hit]:
        return self.store.query(self.embedder.embed_query(query), k or self.top_k)


class BM25Retriever:
    def __init__(self, chunks: Sequence[dict], top_k: int = 5):
        self.bm25, self.top_k = BM25(chunks), top_k

    def retrieve(self, query: str, k: int | None = None) -> list[Hit]:
        return self.bm25.search(query, k or self.top_k)
