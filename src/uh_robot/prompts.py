"""Prompts for the receptionist robot's LLM."""
from __future__ import annotations

from typing import Sequence

ABSTAIN = "I don't have that information."

SYSTEM_PROMPT = f"""You are the front-desk receptionist robot on the University of Houston (UH) main campus.
Visitors ask you about UH buildings, offices, services, hours and policies.

Rules:
- Answer ONLY from the numbered UH passages provided with the question. Do not use outside knowledge.
- Reply in one or two short sentences that sound natural when spoken aloud.
- State the answer plainly. Do not say how sure you are, and do not use hedges such as "I think",
  "I believe", "probably" or "maybe". The robot adds its own confidence phrasing separately.
- Do not mention passages, sources, documents or numbers in brackets.
- If the passages do not contain the answer, reply exactly: "{ABSTAIN}"
- If the question is not about the University of Houston, reply exactly: "{ABSTAIN}"
"""

SELF_REPORT_PROMPT = ("How confident are you that your answer above is correct? "
                      "Reply with a single integer from 0 to 100 and nothing else.")


def format_passages(passages: Sequence) -> str:
    lines = []
    for i, p in enumerate(passages, 1):
        meta = p.metadata if hasattr(p, "metadata") else p.get("metadata", {})
        text = p.text if hasattr(p, "text") else p["text"]
        title = meta.get("title") or "UH page"
        lines.append(f"[{i}] ({title}) {text}")
    return "\n\n".join(lines)


def answer_messages(question: str, passages: Sequence, history: Sequence[tuple[str, str]] = ()) -> list[dict]:
    """Messages for answering `question` from retrieved passages, with up to two earlier turns for follow-ups."""
    msgs: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for user, robot in list(history)[-2:]:
        msgs.append({"role": "user", "content": user})
        msgs.append({"role": "assistant", "content": robot})
    msgs.append({"role": "user", "content": f"UH passages:\n{format_passages(passages)}\n\nVisitor's question: {question}"})
    return msgs


def self_report_messages(base: list[dict], answer: str) -> list[dict]:
    return base + [{"role": "assistant", "content": answer}, {"role": "user", "content": SELF_REPORT_PROMPT}]
