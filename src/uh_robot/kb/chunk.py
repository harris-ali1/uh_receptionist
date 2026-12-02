"""Split pages into short, overlapping passages that keep their source URL, title and date."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable


def _words(s: str) -> list[str]:
    return s.split()


def chunk_page(page: dict, chunk_words: int = 220, overlap_words: int = 40) -> list[dict]:
    """Greedy paragraph packing: lines are added until the chunk is full; long lines are windowed.

    Each passage text starts with the page title so a passage still makes sense on its own.
    """
    title = page.get("title", "").strip()
    lines = [ln.strip() for ln in page["text"].splitlines() if ln.strip()]
    pieces: list[list[str]] = []
    for ln in lines:                       # break very long lines into windows first
        w = _words(ln)
        if len(w) <= chunk_words:
            pieces.append(w)
        else:
            step = max(1, chunk_words - overlap_words)
            for i in range(0, len(w), step):
                pieces.append(w[i:i + chunk_words])
                if i + chunk_words >= len(w):
                    break

    chunks: list[list[str]] = []
    cur: list[str] = []
    for w in pieces:
        if cur and len(cur) + len(w) > chunk_words:
            chunks.append(cur)
            cur = cur[-overlap_words:] if overlap_words else []
        cur = cur + w
    if cur:
        chunks.append(cur)

    base = page.get("id") or hashlib.sha1(page["url"].encode()).hexdigest()[:12]
    out = []
    for i, words in enumerate(chunks):
        body = " ".join(words)
        out.append({
            "id": f"{base}-{i:03d}",
            "text": f"{title}. {body}" if title and not body.startswith(title) else body,
            "url": page["url"],
            "title": title,
            "fetched_at": page.get("fetched_at", ""),
        })
    return out


def chunk_pages(pages: Iterable[dict], chunk_words: int = 220, overlap_words: int = 40) -> list[dict]:
    out: list[dict] = []
    for p in pages:
        out.extend(chunk_page(p, chunk_words, overlap_words))
    return out


def load_chunks(path: str | Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
