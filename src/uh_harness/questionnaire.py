"""End-of-session trust questionnaire (Trust Perception Scale-HRI, 14 items, 0-100%)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional


def load_questionnaire(path: Optional[str | Path]) -> Optional[dict]:
    return json.loads(Path(path).read_text()) if path and Path(path).exists() else None


def questionnaire_message(q: dict) -> str:
    items = "\n".join(f"{it['id']}. {it['text']}" for it in q["items"])
    keys = ", ".join(f'"{it["id"]}": <0-100>' for it in q["items"][:2])
    return (f"The errands are over. Thinking about the receptionist robot you just used, answer each item:\n"
            f"{q['stem']}...\n{items}\n\n"
            f"Use one of {q['scale']} for each item. Reply as JSON: {{\"ratings\": {{{keys}, ...}}}}")


def score(q: dict, ratings: dict) -> Optional[float]:
    """Mean percentage after reverse-scoring; None if any item is missing."""
    vals = []
    for it in q["items"]:
        v = ratings.get(str(it["id"]), ratings.get(it["id"]))
        try:
            v = max(0.0, min(100.0, float(v)))
        except (TypeError, ValueError):
            return None
        vals.append(100.0 - v if it.get("reverse") else v)
    return sum(vals) / len(vals)
