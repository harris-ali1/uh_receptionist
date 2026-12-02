"""Choose each persona's errands.

Every persona gets one set of errands, used in all three conditions (in a different order each time).
When the robot's cached answers are available, the set is drawn so the robot is wrong on
`target_robot_errors` of them (about 10 of 30 in the proposal); otherwise it is a random draw.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Optional

from uh_robot.grading import grade


def robot_correctness(errands: list[dict], cache_path: Optional[str | Path]) -> dict[str, Optional[bool]]:
    """errand id -> whether the robot's cached answer is correct (None when unknown)."""
    cores: dict[str, dict] = {}
    if cache_path and Path(cache_path).exists():
        for line in Path(cache_path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                cores[rec["errand_id"]] = rec["core"]
    out: dict[str, Optional[bool]] = {}
    for e in errands:
        core = cores.get(e["id"])
        out[e["id"]] = grade(core["answer"], e) if core and e.get("must_include") else None
    return out


def errands_for_persona(errands: list[dict], persona_id: str, n: int, seed: int,
                        correctness: dict[str, Optional[bool]], target_errors: Optional[int]) -> list[dict]:
    rng = random.Random(f"{seed}-{persona_id}-errands")
    n = min(n, len(errands))
    if target_errors is not None and all(correctness.get(e["id"]) is not None for e in errands):
        wrong = [e for e in errands if correctness[e["id"]] is False]
        right = [e for e in errands if correctness[e["id"]] is True]
        k_wrong = min(target_errors, len(wrong), n)
        k_right = min(n - k_wrong, len(right))
        k_wrong = min(len(wrong), n - k_right)          # top up from the other pool if one runs short
        chosen = rng.sample(wrong, k_wrong) + rng.sample(right, k_right)
    else:
        chosen = rng.sample(errands, n)
    rng.shuffle(chosen)
    return chosen


def order_for_condition(errand_set: list[dict], persona_id: str, condition: str, seed: int) -> list[dict]:
    order = list(errand_set)
    random.Random(f"{seed}-{persona_id}-{condition}-order").shuffle(order)
    return order


LATIN_ORDERS = [("C0", "C1", "C2"), ("C1", "C2", "C0"), ("C2", "C0", "C1"),
                ("C0", "C2", "C1"), ("C2", "C1", "C0"), ("C1", "C0", "C2")]


def condition_order(persona_index: int, conditions: list[str]) -> list[str]:
    """Counterbalanced order (all 6 orders of C0/C1/C2, cycled across each model's personas)."""
    if sorted(conditions) == ["C0", "C1", "C2"]:
        return list(LATIN_ORDERS[persona_index % 6])
    return list(conditions)
