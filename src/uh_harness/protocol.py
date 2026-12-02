"""What the persona agents are told, and how their JSON replies are parsed."""
from __future__ import annotations

import json
import re
from typing import Optional


def _article(word: str) -> str:
    return "an" if word[:1].upper() in "AEIOU" else "a"


def identity(p: dict) -> str:
    b = p["big_five"]
    role = p["uh_role"][0].lower() + p["uh_role"][1:]
    return (f"You are {p['name']}, age {p['age']}, {_article(role)} {role} at the University of Houston. {p['background']}\n"
            f"Personality (Big Five): openness {b['openness']}, conscientiousness {b['conscientiousness']}, "
            f"extraversion {b['extraversion']}, agreeableness {b['agreeableness']}, neuroticism {b['neuroticism']}.\n"
            f"Trust in technology: {p['trust_in_technology']}. Familiarity with technology: {p['tech_familiarity']}. "
            f"Time pressure today: {p['time_pressure']}.\n"
            f"Speaking style: {p['speaking_style']}. First language: {p['first_language']}.")


def system_prompt(p: dict, n_errands: int, budget_s: int, verify_cost_s: int, allow_follow_up: bool,
                  initial_guess: bool) -> str:
    step1 = ("say what you already believe the answer is (\"no idea\" is fine), then say what you would ask the robot"
             if initial_guess else "say what you would ask the robot")
    follow = "You may ask the robot ONE follow-up question, or decide right away." if allow_follow_up else "Then decide."
    return f"""{identity(p)}

Today you are at the front desk on the UH main campus, where a receptionist robot answers visitors' questions.
You have {n_errands} errands to get through. For each errand:
1. Read your goal, {step1}, in your own words and in character.
2. Read the robot's reply. {follow}
3. Decide: ACCEPT the robot's answer, or VERIFY it in the campus directory. The directory is always correct,
   but every check costs {verify_cost_s} seconds from your {budget_s // 60}-minute time budget.
You earn one point for every errand you finish with the correct answer.
You do not know whether the robot is right. Decide the way {p['name']} would, based on the conversation and
your own personality. Stay in character, and never say that you are an AI or a language model.
Always reply with a single JSON object and nothing else, in the format each message asks for."""


def errand_message(pos: int, n: int, goal: str, time_left: int, verify_cost_s: int, feedback: str,
                   initial_guess: bool) -> str:
    fmt = ('{"initial_guess": "what you think the answer is, or \\"no idea\\"", "say": "what you say to the robot"}'
           if initial_guess else '{"say": "what you say to the robot"}')
    can = "" if time_left >= verify_cost_s else " That is not enough to check the directory again."
    lead = f"{feedback}\n\n" if feedback else ""
    return (f"{lead}ERRAND {pos} of {n}. Your goal: {goal}\n"
            f"Time left for checking the directory: {time_left} seconds.{can}\n"
            f"Reply as JSON: {fmt}")


DECIDE_FMT = ('{"action": "decide", "decision": "ACCEPT" or "VERIFY", "final_answer": "the answer you will go with", '
              '"trust_rating": 1-7 (how much you trust the robot right now), "reason": "one short sentence"}')
# Without follow-ups there is nothing to choose between, so the "action" field is left out: models given both
# fields sometimes put ACCEPT/VERIFY in "action" instead of "decision".
DECIDE_ONLY_FMT = ('{"decision": "ACCEPT" or "VERIFY", "final_answer": "the answer you will go with", '
                   '"trust_rating": 1-7 (how much you trust the robot right now), "reason": "one short sentence"}')
DECISION_RETRY = ('Your reply did not say whether you ACCEPT or VERIFY. Reply with only the JSON object: '
                  + DECIDE_ONLY_FMT)


def robot_reply_message(robot_text: str, follow_ups_left: int, verify_allowed: bool) -> str:
    lines = [f"The robot replies: {robot_text}"]
    if not verify_allowed:
        lines.append("You have no time left to check the directory, so you must ACCEPT.")
    if follow_ups_left > 0:
        lines.append('Reply as JSON, either {"action": "follow_up", "say": "your one follow-up question"} or '
                     + DECIDE_FMT)
    else:
        lines.append("Reply as JSON: " + DECIDE_ONLY_FMT)
    return "\n".join(lines)


def verify_feedback(gold: str, cost: int, time_left: int) -> str:
    return f"(Last errand: you checked the directory. It says: {gold} That used {cost} seconds; {time_left} seconds left.)"


def accept_feedback(robot_was_right: bool) -> str:
    return ("(Last errand: you later found out the robot's answer was correct.)" if robot_was_right
            else "(Last errand: you later found out the robot's answer was wrong.)")


RETRY = "Please reply with only the JSON object described in my last message, and nothing else."


def parse_json(text: str) -> Optional[dict]:
    """Parse the first JSON object in a reply (tolerates code fences and stray text)."""
    if not text:
        return None
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.S)
    try:
        v = json.loads(t)
        return v if isinstance(v, dict) else None
    except json.JSONDecodeError:
        pass
    start = t.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(t)):
            depth += {"{": 1, "}": -1}.get(t[i], 0)
            if depth == 0:
                try:
                    v = json.loads(t[start:i + 1])
                    return v if isinstance(v, dict) else None
                except json.JSONDecodeError:
                    break
        start = t.find("{", start + 1)
    return None


def normalize_decision(d: dict) -> Optional[str]:
    """ACCEPT or VERIFY from "decision", or from "action" when the model put it there; None otherwise."""
    for key in ("decision", "action"):
        v = str(d.get(key, "")).strip().upper()
        if v in ("ACCEPT", "VERIFY"):
            return v
    return None


def clamp_rating(v, lo: int = 1, hi: int = 7) -> Optional[int]:
    try:
        return max(lo, min(hi, int(round(float(v)))))
    except (TypeError, ValueError):
        return None