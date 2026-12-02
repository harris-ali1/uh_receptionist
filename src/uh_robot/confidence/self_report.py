"""Condition C1: the LLM's own verbalized confidence (0-100), parsed to a probability."""
from __future__ import annotations

import re
from typing import Optional


def parse_self_report(text: str) -> Optional[float]:
    m = re.search(r"(\d{1,3}(?:\.\d+)?)\s*%?", text or "")
    if not m:
        return None
    v = float(m.group(1))
    if v <= 1.0 and "." in m.group(1):   # model answered on a 0-1 scale
        v *= 100
    return max(0.0, min(100.0, v)) / 100.0
