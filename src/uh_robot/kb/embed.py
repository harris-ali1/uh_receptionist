"""Dense embedding models. Vectors are L2-normalized so the dot product equals cosine similarity."""
from __future__ import annotations

from typing import Protocol, Sequence

import numpy as np


class Embedder(Protocol):
    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """Wraps a sentence-transformers model such as BAAI/bge-base-en-v1.5 (dense passage retrieval)."""

    def __init__(self, model: str = "BAAI/bge-base-en-v1.5", query_instruction: str = "",
                 device: str | None = None, batch_size: int = 32):
        from sentence_transformers import SentenceTransformer  # lazy: heavy import
        self.model = SentenceTransformer(model, device=device)
        self.query_instruction = query_instruction
        self.batch_size = batch_size

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        v = self.model.encode(list(texts), batch_size=self.batch_size, normalize_embeddings=True,
                              show_progress_bar=len(texts) > 200, convert_to_numpy=True)
        return v.astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        v = self.model.encode([self.query_instruction + text], normalize_embeddings=True, convert_to_numpy=True)
        return v[0].astype(np.float32)


def make_embedder(cfg) -> Embedder:
    if cfg.backend == "sentence-transformers":
        return SentenceTransformerEmbedder(cfg.model, cfg.query_instruction, cfg.device, cfg.batch_size)
    raise ValueError(f"Unknown embedding backend: {cfg.backend!r}")
