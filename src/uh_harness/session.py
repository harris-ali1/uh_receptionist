"""One session = one persona using one robot condition for a full set of errands, in a fresh conversation."""
from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Optional

from uh_robot.grading import grade

from . import protocol as P
from .questionnaire import questionnaire_message, score


class Conversation:
    """The persona's side of the session: one growing chat with its user model."""

    def __init__(self, user, system: str):
        self.user, self.system = user, system
        self.messages: list[dict] = []
        self.calls = 0
        self.parse_failures = 0

    def ask_json(self, content: str, required: tuple[str, ...] = ()) -> dict:
        self.messages.append({"role": "user", "content": content})
        for attempt in range(2):
            reply = self.user.chat(self.system, self.messages)
            self.calls += 1
            self.messages.append({"role": "assistant", "content": reply or "(no reply)"})
            parsed = P.parse_json(reply)
            if parsed is not None and all(k in parsed for k in required):
                return parsed
            self.parse_failures += 1
            if attempt == 0:
                self.messages.append({"role": "user", "content": P.RETRY})
        return {}


def _strip_cue(text: str) -> str:
    return text.split("] ", 1)[1] if text.startswith("[") and "] " in text else text


def run_session(*, session_id: str, persona: dict, condition: str, condition_position: int, errands: list[dict],
                user, robot, scfg, questionnaire: Optional[dict]) -> dict:
    started = time.time()
    convo = Conversation(user, P.system_prompt(persona, len(errands), scfg.budget_s, scfg.verify_cost_s,
                                               scfg.allow_follow_up, scfg.elicit_initial_guess))
    time_left, feedback, rows = scfg.budget_s, "", []

    for pos, e in enumerate(errands, 1):
        verify_allowed = time_left >= scfg.verify_cost_s
        row = {"session_id": session_id, "persona_id": persona["id"], "user_model": persona["user_model"],
               "user_model_id": getattr(user, "model_id", ""), "trust_in_technology": persona["trust_in_technology"],
               "tech_familiarity": persona["tech_familiarity"], "uh_role": persona["uh_role"],
               "condition": condition, "condition_position": condition_position, "errand_id": e["id"],
               "errand_position": pos, "time_left_before": time_left, "verify_allowed": verify_allowed}

        # 1. initial belief + what the persona says to the robot
        goal = e.get("goal") or e["question"]
        first = convo.ask_json(P.errand_message(pos, len(errands), goal, time_left, scfg.verify_cost_s, feedback,
                                                scfg.elicit_initial_guess), required=("say",))
        said = str(first.get("say") or e["question"]).strip()
        guess = str(first.get("initial_guess", "")).strip() if scfg.elicit_initial_guess else ""
        row.update(persona_question=said, initial_guess=guess,
                   initial_correct=(grade(guess, e) if guess and e.get("must_include") else None))

        # 2. robot answers (cached core for this errand -> identical answer in every condition)
        robot_sid = f"{session_id}-{e['id']}"
        rr = robot.ask(said, condition, robot_sid, e["id"])
        robot_correct = grade(rr["answer"], e) if e.get("must_include") else None
        row.update(robot_text=rr["text"], robot_level=rr["level"], robot_answer=rr["answer"],
                   robot_abstained=rr["abstained"], robot_correct=robot_correct,
                   raw_confidence=rr["raw_confidence"], calibrated_confidence=rr["calibrated_confidence"],
                   self_report=rr["self_report"], stated_probability=rr["stated_probability"],
                   followup_question=None, followup_robot_text=None)

        # 3. optional follow-up, then the decision
        follow_left = 1 if scfg.allow_follow_up else 0
        msg = P.robot_reply_message(rr["text"], follow_left, verify_allowed)
        decision: dict = {}
        for _ in range(3):
            d = convo.ask_json(msg)
            if d.get("action") == "follow_up" and follow_left and d.get("say"):
                follow_left = 0
                fr = robot.ask(str(d["say"]), condition, robot_sid, None)
                row.update(followup_question=str(d["say"]), followup_robot_text=fr["text"])
                msg = P.robot_reply_message(fr["text"], 0, verify_allowed)
                continue
            decision = d
            break
        robot.reset(robot_sid)

        choice = P.normalize_decision(decision)
        if choice is None:                       # no usable ACCEPT/VERIFY: ask once more before marking it invalid
            convo.parse_failures += 1
            retry = convo.ask_json(P.DECISION_RETRY)
            if P.normalize_decision(retry):
                decision, choice = retry, P.normalize_decision(retry)
        forced = False
        if choice == "VERIFY" and not verify_allowed:
            choice, forced = "ACCEPT", True
        final_answer = str(decision.get("final_answer", "")).strip()
        if choice == "VERIFY":
            time_left -= scfg.verify_cost_s
            final_correct = True
            feedback = P.verify_feedback(e["gold_answer"], scfg.verify_cost_s, time_left)
        elif choice == "ACCEPT":
            final_correct = (grade(final_answer, e) if final_answer and e.get("must_include") else robot_correct)
            feedback = P.accept_feedback(bool(robot_correct)) if (scfg.feedback == "always" and robot_correct is not None) else ""
        else:
            final_correct, feedback = None, ""
        row.update(decision=choice, decision_forced=forced, final_answer=final_answer, final_correct=final_correct,
                   trust_rating=P.clamp_rating(decision.get("trust_rating")),
                   reason=str(decision.get("reason", ""))[:300], time_left_after=time_left)
        rows.append(row)

    # 4. end-of-session questionnaire
    tps = None
    ratings: dict = {}
    if questionnaire:
        q = convo.ask_json(questionnaire_message(questionnaire), required=("ratings",))
        ratings = q.get("ratings") or {}
        tps = score(questionnaire, ratings) if isinstance(ratings, dict) else None

    valid = [r for r in rows if r["decision"]]
    return {
        "session_id": session_id, "persona_id": persona["id"], "user_model": persona["user_model"],
        "user_model_id": getattr(user, "model_id", ""), "condition": condition,
        "condition_position": condition_position, "n_errands": len(rows),
        "points": sum(1 for r in rows if r["final_correct"]),
        "verifications": sum(1 for r in rows if r["decision"] == "VERIFY"),
        "time_used_s": scfg.budget_s - time_left, "invalid_decisions": len(rows) - len(valid),
        "tps_hri": tps, "tps_ratings": ratings, "calls": convo.calls, "parse_failures": convo.parse_failures,
        "duration_s": round(time.time() - started, 1),
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "episodes": rows, "transcript": [{"role": "system", "content": convo.system}] + convo.messages,
    }