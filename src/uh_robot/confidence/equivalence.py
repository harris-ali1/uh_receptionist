"""Decide whether two answers to the same question mean the same thing.

NLIEquivalence follows semantic uncertainty (Kuhn et al., 2023): two answers are equivalent when each
entails the other, judged by an NLI cross-encoder with the question prepended to both.
LexicalEquivalence is an offline fallback based on normalized token overlap.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Protocol

from ..prompts import ABSTAIN


class Equivalence(Protocol):
    def equivalent(self, question: str, a: str, b: str) -> bool: ...


def is_abstention(answer: str) -> bool:
    a = answer.lower()
    return ABSTAIN.lower().rstrip(".") in a or "don't have that information" in a or "do not have that information" in a


class NLIEquivalence:
    def __init__(self, model: str = "cross-encoder/nli-deberta-v3-base", device: str | None = None):
        from sentence_transformers import CrossEncoder  # lazy import
        self.model = CrossEncoder(model, device=device)
        id2label = {int(k): v.lower() for k, v in getattr(self.model.model.config, "id2label", {}).items()}
        named = [i for i, lab in id2label.items() if "entail" in lab]
        # cross-encoder/nli-deberta-v3-base uses [contradiction, entailment, neutral] with generic label names
        self.entail_idx = named[0] if named else 1
        self._cache: dict[tuple[str, str], bool] = {}

    def _entails(self, pairs: list[tuple[str, str]]) -> list[bool]:
        todo = [p for p in pairs if p not in self._cache]
        if todo:
            logits = self.model.predict(todo, convert_to_numpy=True)
            for p, row in zip(todo, logits):
                self._cache[p] = int(row.argmax()) == self.entail_idx
        return [self._cache[p] for p in pairs]

    def equivalent(self, question: str, a: str, b: str) -> bool:
        if is_abstention(a) or is_abstention(b):
            return is_abstention(a) and is_abstention(b)
        if _norm(a) == _norm(b):
            return True
        pa, pb = f"{question} {a}", f"{question} {b}"
        ab, ba = self._entails([(pa, pb), (pb, pa)])
        return ab and ba


class LexicalEquivalence:
    """Offline fallback: answers match if their content words overlap strongly and key tokens agree."""

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold

    def equivalent(self, question: str, a: str, b: str) -> bool:
        if is_abstention(a) or is_abstention(b):
            return is_abstention(a) and is_abstention(b)
        q = set(_content(question))
        ta, tb = set(_content(a)) - q, set(_content(b)) - q
        if not ta or not tb:
            return _norm(a) == _norm(b)
        ka, kb = _keys(a), _keys(b)          # numbers / room codes must not conflict
        if ka and kb and ka != kb:
            return False
        jacc = len(ta & tb) / len(ta | tb)
        contain = len(ta & tb) / min(len(ta), len(tb))
        return jacc >= self.threshold or contain >= 0.8


_STOP = set("""a an the is are was were be been it its this that these those to of in on at for from by with and or
but you your can will would should could i we they he she there here yes no located location find get
building hall center office please also which who what where when how""".split())


@lru_cache(maxsize=4096)
def _norm(s: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", s.lower()))


def _content(s: str) -> list[str]:
    return [t for t in _norm(s).split() if t not in _STOP]


def _keys(s: str) -> frozenset:
    return frozenset(re.findall(r"\b\d+[a-z]?\b|\b[A-Z]{2,5}\d?\b", s))


def make_equivalence(cfg) -> Equivalence:
    if cfg.equivalence == "nli":
        return NLIEquivalence(cfg.nli_model)
    if cfg.equivalence == "lexical":
        return LexicalEquivalence()
    raise ValueError(f"Unknown equivalence method: {cfg.equivalence!r}")
