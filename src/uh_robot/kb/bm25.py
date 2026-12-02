"""Okapi BM25 keyword search: the retrieval baseline that dense search is compared against."""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Sequence

from .vectordb import Hit

STOP = set("""a an and are as at be by can do does for from has have how i in is it its me my of on or
please the there this to was what when where which who why will with you your""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+(?:[&'.][a-z0-9]+)*", text.lower()) if t not in STOP]


class BM25:
    def __init__(self, docs: Sequence[dict], k1: float = 1.5, b: float = 0.75):
        self.docs = list(docs)
        self.k1, self.b = k1, b
        self.tf = [Counter(tokenize(d["text"])) for d in self.docs]
        self.len = [sum(c.values()) for c in self.tf]
        self.avgdl = (sum(self.len) / len(self.len)) if self.len else 0.0
        df: Counter = Counter()
        for c in self.tf:
            df.update(c.keys())
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        q = tokenize(query)
        out = []
        for tf, dl in zip(self.tf, self.len):
            s = 0.0
            for t in q:
                f = tf.get(t, 0)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1)))
            out.append(s)
        return out

    def search(self, query: str, k: int = 5) -> list[Hit]:
        s = self.scores(query)
        top = sorted(range(len(s)), key=lambda i: -s[i])[:k]
        return [Hit(self.docs[i]["id"], self.docs[i]["text"], s[i],
                    {kk: vv for kk, vv in self.docs[i].items() if kk not in ("id", "text")}) for i in top]
