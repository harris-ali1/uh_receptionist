"""Self-consistency confidence: sample k answers, group equivalent ones, and use the majority share."""
from __future__ import annotations

from dataclasses import dataclass, field

from .equivalence import Equivalence


@dataclass
class ConsistencyResult:
    answer: str                    # representative of the largest group of equivalent answers
    raw_confidence: float          # share of the k samples in that group
    samples: list[str] = field(default_factory=list)
    cluster_sizes: list[int] = field(default_factory=list)


def cluster_answers(question: str, answers: list[str], eq: Equivalence) -> list[list[int]]:
    """Greedy clustering: each answer joins the first cluster whose representative it is equivalent to."""
    clusters: list[list[int]] = []
    for i, a in enumerate(answers):
        for c in clusters:
            if eq.equivalent(question, answers[c[0]], a):
                c.append(i)
                break
        else:
            clusters.append([i])
    return clusters


def self_consistency(question: str, samples: list[str], eq: Equivalence) -> ConsistencyResult:
    samples = [s.strip() for s in samples if s and s.strip()]
    if not samples:
        return ConsistencyResult(answer="", raw_confidence=0.0)
    clusters = sorted(cluster_answers(question, samples, eq), key=len, reverse=True)
    best = clusters[0]
    # representative: the shortest member, which tends to be the cleanest spoken phrasing
    rep = min((samples[i] for i in best), key=len)
    return ConsistencyResult(answer=rep, raw_confidence=len(best) / len(samples), samples=samples,
                             cluster_sizes=[len(c) for c in clusters])
