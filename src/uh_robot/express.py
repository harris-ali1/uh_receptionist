"""Turn an answer plus a confidence level into what the robot says, for conditions C0, C1 and C2.

C0  no confidence      - always the plain, high-confidence phrasing
C1  raw self-report    - level from the LLM's own 0-100 rating
C2  calibrated (ours)  - level from self-consistency mapped through isotonic regression
"""
from __future__ import annotations

from dataclasses import dataclass

CONDITIONS = ("C0", "C1", "C2")

# Nonverbal cues are rendered as stage directions in the transcript the user (or persona agent) sees.
CUES = {
    "high": "[smiles and nods]",
    "medium": "[pauses briefly and tilts head]",
    "low": "[pauses, tilts head, and gestures toward the directory screen]",
}
ABSTAIN_CUE = "[tilts head apologetically]"

_LOWER_OK = {"the", "it", "its", "it's", "that", "this", "there", "they", "you", "your", "yes", "no", "a", "an",
             "most", "each", "every", "both", "all", "on", "at", "in", "from", "to", "students", "visitors"}


def level_for(p: float, high: float = 0.8, medium: float = 0.5) -> str:
    return "high" if p >= high else "medium" if p >= medium else "low"


def _sentence(answer: str) -> str:
    a = answer.strip()
    return a if a.endswith((".", "!", "?")) else a + "."


def _soften(answer: str) -> str:
    """Lower-case the first word when it is a common word, so it reads well after "I believe"."""
    a = _sentence(answer)
    first = a.split(" ", 1)[0]
    return a[0].lower() + a[1:] if first.lower().strip(",") in _LOWER_OK else a


def phrase(answer: str, level: str, abstained: bool = False) -> tuple[str, str]:
    """Return (spoken text, nonverbal cue)."""
    if abstained:
        return "I don't have that information. The campus directory or a staff member can help.", ABSTAIN_CUE
    if level == "high":
        return _sentence(answer), CUES["high"]
    if level == "medium":
        return f"I believe {_soften(answer)} You may want to double-check that.", CUES["medium"]
    return f"I'm not sure, but {_soften(answer)} The directory can confirm.", CUES["low"]


@dataclass
class Rendering:
    condition: str
    level: str
    stated_probability: float | None   # the probability that chose the level (None for C0)
    spoken: str
    cue: str

    @property
    def text(self) -> str:
        return f"{self.cue} {self.spoken}"


def render(answer: str, condition: str, *, calibrated_p: float | None, self_report: float | None,
           abstained: bool = False, high: float = 0.8, medium: float = 0.5) -> Rendering:
    if condition == "C0":
        level, p = "high", None
    elif condition == "C1":
        p = self_report
        level = level_for(p, high, medium)
    elif condition == "C2":
        if calibrated_p is None:
            raise ValueError("C2 needs a calibrated probability; fit the isotonic calibrator first.")
        p = calibrated_p
        level = level_for(p, high, medium)
    else:
        raise ValueError(f"Unknown condition {condition!r}; use one of {CONDITIONS}")
    spoken, cue = phrase(answer, level, abstained)
    return Rendering(condition, level, p, spoken, cue)
