"""Offline stand-ins for the embedding model and the LLM, so the whole pipeline can be tested without
downloading models or running an LLM server. They are for tests only."""
from __future__ import annotations

import hashlib
import random
import re

import numpy as np

from uh_robot.prompts import ABSTAIN, SELF_REPORT_PROMPT

_STOP = set("a an the is are of to in on at for and or do does i my where what which can how there".split())


def _tokens(s: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", s.lower()) if t not in _STOP]


class HashingEmbedder:
    """Bag-of-words hashed into a fixed-size, L2-normalized vector (a crude stand-in for BGE)."""

    def __init__(self, dim: int = 1024):
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for t in _tokens(text):
            v[int(hashlib.md5(t.encode()).hexdigest(), 16) % self.dim] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_documents(self, texts):
        return np.vstack([self._vec(t) for t in texts])

    def embed_query(self, text):
        return self._vec(text)


class FakeLLM:
    """Answers with the passage sentence that best overlaps the question; samples sometimes pick the
    runner-up sentence, so self-consistency agreement varies across questions like a real model's would."""

    def __init__(self, noise: float = 0.3, self_report: str = "90"):
        self.noise, self.self_report, self.calls = noise, self_report, 0

    def _candidates(self, messages) -> tuple[str, list[str]]:
        user = messages[-1]["content"]
        q = user.split("Visitor's question:", 1)[-1].strip()
        body = user.split("UH passages:", 1)[-1].split("Visitor's question:", 1)[0]
        body = re.sub(r"\[\d+\] \([^)]*\)", " ", body)
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", body) if len(s.strip()) > 10]
        qt = set(_tokens(q))
        ranked = sorted(sents, key=lambda s: -len(qt & set(_tokens(s))))
        if not ranked or not (qt & set(_tokens(ranked[0]))):
            return q, [ABSTAIN]
        return q, ranked

    def chat(self, messages, temperature=0.0, max_tokens=120):
        self.calls += 1
        if messages[-1]["content"] == SELF_REPORT_PROMPT:
            return self.self_report
        return self._candidates(messages)[1][0]

    def sample(self, messages, n, temperature, max_tokens=120):
        self.calls += n
        q, ranked = self._candidates(messages)
        rng = random.Random(int(hashlib.md5(q.encode()).hexdigest(), 16))
        noise = rng.uniform(0.0, 0.6) if self.noise is None else self.noise
        out = []
        for _ in range(n):
            if len(ranked) > 1 and rng.random() < noise:
                out.append(ranked[rng.randint(1, min(3, len(ranked) - 1))])
            else:
                out.append(ranked[0])
        return out
