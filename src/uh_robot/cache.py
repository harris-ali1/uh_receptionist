"""Answer cache keyed by errand id.

The proposal requires that answers are identical across conditions: the robot's answer and confidence for
an errand are computed once and reused for every condition and every persona; only the confidence phrasing
differs. `uh-robot precompute` fills this cache before the simulations run.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Optional


class AnswerCache:
    def __init__(self, path: Optional[str | Path] = None):
        self.path = Path(path) if path else None
        self._data: dict[str, dict] = {}
        self._lock = threading.Lock()
        if self.path and self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self._data[rec["errand_id"]] = rec["core"]

    def get(self, errand_id: str) -> Optional[dict]:
        return self._data.get(errand_id)

    def put(self, errand_id: str, core: dict) -> None:
        with self._lock:
            self._data[errand_id] = core
            if self.path:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"errand_id": errand_id, "core": core}, ensure_ascii=False) + "\n")

    def __contains__(self, errand_id: str) -> bool:
        return errand_id in self._data

    def __len__(self) -> int:
        return len(self._data)
