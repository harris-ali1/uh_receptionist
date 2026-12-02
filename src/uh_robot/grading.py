"""Grade robot answers against verified errand answers, and load the errand bank.

An errand record (JSONL) looks like:
{"id": "E001", "split": "calibration" | "study", "question": "...", "gold_answer": "...",
 "must_include": [["welcome center"]], "gold_url": "https://www.uh.edu/..."}

`must_include` is a list of groups; every group must be matched by at least one of its alternatives
(case-insensitive). When it is missing, the answer is graded by semantic equivalence to `gold_answer`.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

from .confidence.equivalence import Equivalence, is_abstention


def _norm(s: str) -> str:
    return " ".join(re.findall(r"[a-z0-9&/]+", s.lower()))


def grade(answer: str, errand: dict, eq: Optional[Equivalence] = None) -> bool:
    if not answer or is_abstention(answer):
        return False                          # every errand has an answer in the KB, so abstaining is wrong
    groups = errand.get("must_include")
    if groups:
        a = f" {_norm(answer)} "
        return all(any(f" {_norm(alt)} " in a or _norm(alt) in a for alt in group) for group in groups)
    if eq is None:
        raise ValueError(f"Errand {errand.get('id')} has no must_include; pass an equivalence model.")
    return eq.equivalent(errand["question"], answer, errand["gold_answer"])


def load_errands(path: str | Path, split: Optional[str] = None) -> list[dict]:
    rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    return [r for r in rows if split in (None, "all") or r.get("split") == split]
