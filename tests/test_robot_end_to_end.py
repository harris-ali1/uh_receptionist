"""End-to-end: UH seed pages -> vector DB -> robot answers -> isotonic calibration -> three conditions."""
import socket
import threading
import time
from pathlib import Path

import pytest
import requests

from uh_robot.confidence.calibration import IsotonicCalibrator
from uh_robot.grading import grade, load_errands

ROOT = Path(__file__).resolve().parents[1]


def test_answers_come_from_the_knowledge_base(robot):
    r = robot.respond("Where do I go to get my Cougar Card?", "C1")
    assert "Welcome Center" in r.answer
    assert any("selfguidedtour" in s["url"] for s in r.sources)
    assert r.text.startswith("[")                    # nonverbal cue as a stage direction


def test_out_of_scope_question_abstains(robot):
    r = robot.respond("Who won the 1998 World Cup?", "C1")
    assert r.abstained and "don't have that information" in r.spoken


def test_calibration_and_conditions_share_one_answer(robot):
    errands = load_errands(ROOT / "tests/data/errands_sample.jsonl", "calibration")
    raw, y = [], []
    for e in errands:
        core = robot.core(e["question"])
        raw.append(core.raw_confidence)
        y.append(grade(core.answer, e))
    assert sum(y) >= len(y) // 2                      # the KB supports most errands
    if len(set(y)) < 2:                               # fake model may be right on every item
        raw.append(0.1); y.append(False)
    robot.calibrator = IsotonicCalibrator().fit(raw, y)

    study = load_errands(ROOT / "tests/data/errands_sample.jsonl", "study")[0]
    replies = {c: robot.respond(study["question"], c, errand_id=study["id"]) for c in ("C0", "C1", "C2")}
    answers = {r.answer for r in replies.values()}
    assert len(answers) == 1                          # identical answer across conditions (cached core)
    assert replies["C0"].level == "high"
    assert replies["C2"].calibrated_confidence is not None
    assert robot.cache.get(study["id"]) is not None


def test_follow_up_uses_session_history(robot):
    first = robot.respond("Where is the Writing Center?", "C1")
    follow = robot.respond("And CASA testing?", "C1", session_id=first.session_id)
    assert "CBB" in follow.answer or "Classroom" in follow.answer
    assert len(robot.sessions[first.session_id]) == 2


def _free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def test_rest_api(robot):
    uvicorn = pytest.importorskip("uvicorn")
    from uh_robot.server import create_app
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(create_app(robot), host="127.0.0.1", port=port, log_level="error"))
    t = threading.Thread(target=server.run, daemon=True); t.start()
    s = requests.Session(); s.trust_env = False
    for _ in range(50):
        try:
            if s.get(f"http://127.0.0.1:{port}/health", timeout=1).ok:
                break
        except requests.ConnectionError:
            time.sleep(0.1)
    r = s.post(f"http://127.0.0.1:{port}/ask", json={"question": "Where is the Veteran Services Office?", "condition": "C1"})
    assert r.status_code == 200 and "Student Center North" in r.json()["answer"]
    bad = s.post(f"http://127.0.0.1:{port}/ask", json={"question": "hi", "condition": "C9"})
    assert bad.status_code == 400
    server.should_exit = True; t.join(timeout=5)