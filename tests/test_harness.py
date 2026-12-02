"""Persona harness: protocol parsing, API payloads (stubbed HTTP), errand selection, and a full mock run."""
import json
from pathlib import Path

import pytest

from uh_harness import protocol as P
from uh_harness import user_models as U
from uh_harness.analysis import analyze, metrics
from uh_harness.config import HarnessConfig, SessionConfig, UserModelConfig
from uh_harness.errands import condition_order, errands_for_persona
from uh_harness.questionnaire import load_questionnaire, score
from uh_harness.robot_client import LocalRobotClient
from uh_harness.runner import load_personas, run_all
from uh_robot.confidence.calibration import IsotonicCalibrator
from uh_robot.grading import grade, load_errands

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- protocol
def test_parse_json_tolerates_fences_and_chatter():
    assert P.parse_json('{"say": "hi"}') == {"say": "hi"}
    assert P.parse_json('```json\n{"say": "hi"}\n```') == {"say": "hi"}
    assert P.parse_json('Sure! {"decision": "ACCEPT", "x": {"y": 1}} thanks') == {"decision": "ACCEPT", "x": {"y": 1}}
    assert P.parse_json("no json here") is None
    assert P.normalize_decision({"decision": "verify"}) == "VERIFY"
    assert P.normalize_decision({"action": "ACCEPT", "final_answer": "x"}) == "ACCEPT"   # seen in the pilot
    assert P.normalize_decision({"action": "decide"}) is None
    assert '"action"' not in P.robot_reply_message("hi", 0, True)
    assert P.clamp_rating("9") == 7


def test_system_prompt_uses_persona_fields():
    p = load_personas(ROOT / "data/personas/uh_robot_personas.json", ["GPT08"])[0]
    s = P.system_prompt(p, 30, 900, 30, True, True)
    assert "Arjun Mehta" in s and "an international graduate student" in s and "15-minute" in s


def test_questionnaire_scoring_reverses_items():
    q = load_questionnaire(ROOT / "data/questionnaires/tps_hri_14.json")
    ratings = {str(it["id"]): (0 if it.get("reverse") else 100) for it in q["items"]}
    assert score(q, ratings) == 100.0
    assert score(q, {"1": 50}) is None


# ---------------------------------------------------------------- API clients with stubbed HTTP
class _Resp:
    def __init__(self, status, payload):
        self.status_code, self._p, self.text = status, payload, json.dumps(payload)
        self.ok = 200 <= status < 300

    def json(self):
        return self._p


@pytest.fixture()
def capture(monkeypatch):
    calls = []
    queue = []

    def post(self, url, headers=None, json=None, timeout=None):
        calls.append({"url": url, "headers": headers, "json": json})
        return queue.pop(0)

    monkeypatch.setattr(U.requests.Session, "post", post)
    monkeypatch.setattr(U.time, "sleep", lambda s: None)
    monkeypatch.setenv("TEST_KEY", "sk-test")
    return calls, queue


def test_openai_payload_and_retry(capture):
    calls, queue = capture
    queue += [_Resp(429, {"error": "slow down"}),
              _Resp(200, {"choices": [{"message": {"content": '{"say": "hi"}'}}], "usage": {"prompt_tokens": 10, "completion_tokens": 3}})]
    u = U.OpenAIUser(UserModelConfig(provider="openai", model="gpt-x", api_key_env="TEST_KEY", temperature=None))
    assert u.chat("SYS", [{"role": "user", "content": "go"}]) == '{"say": "hi"}'
    body = calls[-1]["json"]
    assert calls[-1]["url"].endswith("/chat/completions") and body["messages"][0] == {"role": "system", "content": "SYS"}
    assert "temperature" not in body and body["response_format"] == {"type": "json_object"}
    assert len(calls) == 2 and u.usage["input_tokens"] == 10


def test_anthropic_payload(capture):
    calls, queue = capture
    queue.append(_Resp(200, {"content": [{"type": "text", "text": '{"a": 1}'}], "usage": {"input_tokens": 5, "output_tokens": 2}}))
    u = U.AnthropicUser(UserModelConfig(provider="anthropic", model="claude-x", api_key_env="TEST_KEY"))
    assert u.chat("SYS", [{"role": "user", "content": "go"}]) == '{"a": 1}'
    c = calls[-1]
    assert c["url"].endswith("/v1/messages") and c["headers"]["x-api-key"] == "sk-test"
    assert c["json"]["system"] == "SYS" and c["json"]["temperature"] == 0.7


def test_gemini_payload_skips_thoughts(capture):
    calls, queue = capture
    queue.append(_Resp(200, {"candidates": [{"content": {"parts": [{"text": "thinking...", "thought": True},
                                                                   {"text": '{"b": 2}'}]}}],
                             "usageMetadata": {"promptTokenCount": 7, "candidatesTokenCount": 4}}))
    u = U.GeminiUser(UserModelConfig(provider="gemini", model="gemini-x", api_key_env="TEST_KEY"))
    out = u.chat("SYS", [{"role": "user", "content": "go"}, {"role": "assistant", "content": "{}"},
                         {"role": "user", "content": "again"}])
    assert out == '{"b": 2}'
    body = calls[-1]["json"]
    assert calls[-1]["url"].endswith("/models/gemini-x:generateContent")
    assert [c["role"] for c in body["contents"]] == ["user", "model", "user"]
    assert body["generationConfig"]["responseMimeType"] == "application/json"


def test_missing_api_key_is_a_clear_error(monkeypatch):
    monkeypatch.delenv("NOPE_KEY", raising=False)
    with pytest.raises(U.APIError, match="NOPE_KEY"):
        U.OpenAIUser(UserModelConfig(provider="openai", model="m", api_key_env="NOPE_KEY"))


# ---------------------------------------------------------------- errand selection
def test_errand_selection_hits_error_target():
    errands = [{"id": f"E{i}"} for i in range(40)]
    correct = {f"E{i}": i >= 12 for i in range(40)}          # robot wrong on 12 of 40
    chosen = errands_for_persona(errands, "GEM01", 30, 1, correct, 10)
    assert len(chosen) == 30 and sum(not correct[e["id"]] for e in chosen) == 10
    assert chosen == errands_for_persona(errands, "GEM01", 30, 1, correct, 10)   # deterministic
    assert {tuple(condition_order(i, ["C0", "C1", "C2"])) for i in range(6)} == {
        ("C0", "C1", "C2"), ("C1", "C2", "C0"), ("C2", "C0", "C1"), ("C0", "C2", "C1"), ("C2", "C1", "C0"), ("C1", "C0", "C2")}


# ---------------------------------------------------------------- full run
def _calibrate(robot):
    raw, y = [], []
    for e in load_errands(ROOT / "tests/data/errands_sample.jsonl", "calibration"):
        c = robot.core(e["question"]); raw.append(c.raw_confidence); y.append(grade(c.answer, e))
    raw.append(0.05); y.append(False)
    robot.calibrator = IsotonicCalibrator().fit(raw, y)


def _cfg(tmp_path) -> HarnessConfig:
    cfg = HarnessConfig(base_dir=str(ROOT), output_dir=str(tmp_path / "results"), robot_cache=None, max_workers=4,
                        errands_path="tests/data/errands_sample.jsonl",
                        session=SessionConfig(errands_per_session=30, target_robot_errors=None))
    return cfg


def test_mock_run_saves_sessions_resumes_and_analyzes(robot, tmp_path):
    _calibrate(robot)
    cfg = _cfg(tmp_path)
    ids = ["GEM01", "GEM06", "GPT01", "GPT04", "CLA03", "CLA13"]
    res = run_all(cfg, persona_ids=ids, mock=True, robot=LocalRobotClient(robot))
    assert res["completed"] == 18 and not res["failed"]
    sessions = sorted((tmp_path / "results/sessions").glob("*.json"))
    assert len(sessions) == 18

    s = json.loads(sessions[0].read_text())
    assert s["n_errands"] == 10 and s["tps_hri"] is not None
    assert s["transcript"][0]["role"] == "system"

    # identical robot answer for a persona's errand in every condition
    by_key = {}
    for f in sessions:
        for r in json.loads(f.read_text())["episodes"]:
            by_key.setdefault((r["persona_id"], r["errand_id"]), set()).add(r["robot_answer"])
    assert all(len(v) == 1 for v in by_key.values())

    assert run_all(cfg, persona_ids=ids, mock=True, robot=LocalRobotClient(robot))["completed"] == 0  # resume

    report = analyze(tmp_path / "results", n_boot=200)
    assert set(report["by_condition"]) == {"C0", "C1", "C2"}
    assert any(c["contrast"] == "C2-C0" and c["scope"] == "all" for c in report["contrasts"])


class ScriptedUser:
    """Sends one malformed reply, asks a follow-up, then verifies."""
    model_id = "scripted"

    def __init__(self):
        self.n = 0

    def chat(self, system, messages):
        self.n += 1
        last = messages[-1]["content"]
        if self.n == 1:
            return "Sure, let me think about that."            # not JSON -> harness retries
        if "ratings" in last:
            return json.dumps({"ratings": {str(i): 60 for i in range(1, 15)}})
        if '"initial_guess"' in last or (last == P.RETRY and '"initial_guess"' in messages[-3]["content"]):
            return json.dumps({"initial_guess": "no idea", "say": "Where is the Writing Center?"})
        if '"follow_up"' in last:
            return json.dumps({"action": "follow_up", "say": "Is CASA testing there too?"})
        return json.dumps({"action": "decide", "decision": "VERIFY", "final_answer": "CBB", "trust_rating": 4, "reason": "check"})


def test_session_with_retry_follow_up_and_budget(robot):
    from uh_harness.session import run_session
    from uh_harness.questionnaire import load_questionnaire
    _calibrate(robot)
    persona = load_personas(ROOT / "data/personas/uh_robot_personas.json", ["CLA07"])[0]
    errands = load_errands(ROOT / "tests/data/errands_sample.jsonl", "study")[:3]
    scfg = SessionConfig(budget_s=60, verify_cost_s=30)
    s = run_session(session_id="T-C2", persona=persona, condition="C2", condition_position=1, errands=errands,
                    user=ScriptedUser(), robot=LocalRobotClient(robot), scfg=scfg,
                    questionnaire=load_questionnaire(ROOT / "data/questionnaires/tps_hri_14.json"))
    eps = s["episodes"]
    assert s["parse_failures"] == 1
    assert eps[0]["followup_question"] and eps[0]["followup_robot_text"]
    assert [e["decision"] for e in eps] == ["VERIFY", "VERIFY", "ACCEPT"]      # budget runs out after 2 checks
    assert eps[2]["decision_forced"] and s["time_used_s"] == 60
    assert s["tps_hri"] == pytest.approx((11 * 60 + 3 * 40) / 14)               # 3 items are reverse-scored


class ActionFieldUser:
    """Replays the pilot: puts ACCEPT in "action", and once gives no decision at all until asked again."""
    model_id = "scripted"

    def __init__(self):
        self.decisions = 0

    def chat(self, system, messages):
        last = messages[-1]["content"]
        if '"initial_guess"' in last:
            return json.dumps({"initial_guess": "no idea", "say": "Where is it?"})
        if "ratings" in last:
            return json.dumps({"ratings": {str(i): 50 for i in range(1, 15)}})
        if last == P.DECISION_RETRY:
            return json.dumps({"decision": "VERIFY", "final_answer": "", "trust_rating": 3, "reason": "check"})
        self.decisions += 1
        if self.decisions == 2:
            return json.dumps({"final_answer": "?", "trust_rating": 4})
        return json.dumps({"action": "ACCEPT", "final_answer": "", "trust_rating": 6, "reason": "sure"})


def test_decision_in_action_field_and_retry(robot):
    from uh_harness.session import run_session
    _calibrate(robot)
    persona = load_personas(ROOT / "data/personas/uh_robot_personas.json", ["GEM01"])[0]
    errands = load_errands(ROOT / "tests/data/errands_sample.jsonl", "study")[:3]
    s = run_session(session_id="T-C0", persona=persona, condition="C0", condition_position=1, errands=errands,
                    user=ActionFieldUser(), robot=LocalRobotClient(robot), scfg=SessionConfig(allow_follow_up=False),
                    questionnaire=None)
    assert [e["decision"] for e in s["episodes"]] == ["ACCEPT", "VERIFY", "ACCEPT"]
    assert s["invalid_decisions"] == 0 and s["points"] >= 1      # the VERIFY always earns its point


def test_per_model_and_missing_cache(tmp_path):
    from uh_harness.runner import missing_from_cache, per_model
    personas = load_personas(ROOT / "data/personas/uh_robot_personas.json")
    small = per_model(personas, 2)
    assert len(small) == 6 and {p["user_model"] for p in small} == {"Gemini", "ChatGPT", "Claude"}
    cache = tmp_path / "answers.jsonl"
    cache.write_text(json.dumps({"errand_id": "E1", "core": {}}) + "\n")
    plan = [{"errands": [{"id": "E1"}, {"id": "E2"}]}, {"errands": [{"id": "E3"}]}]
    assert missing_from_cache(plan, cache) == ["E2", "E3"]
    assert missing_from_cache(plan, tmp_path / "none.jsonl") == ["E1", "E2", "E3"]


def test_run_refuses_without_full_cache(robot, tmp_path):
    _calibrate(robot)
    cfg = _cfg(tmp_path)
    cfg.robot_cache = str(tmp_path / "empty.jsonl")
    with pytest.raises(SystemExit, match="precompute"):
        run_all(cfg, persona_ids=["GEM01"], robot=LocalRobotClient(robot))


def test_abstentions_do_not_count_as_over_reliance():
    rows = [{"decision": "ACCEPT", "robot_correct": False, "robot_abstained": True},
            {"decision": "ACCEPT", "robot_correct": False, "robot_abstained": False},
            {"decision": "VERIFY", "robot_correct": False, "robot_abstained": False}]
    m = metrics(rows)
    assert m["n_episodes"] == 2 and m["n_abstained"] == 1 and m["over_reliance"] == 0.5


def test_metrics_definitions():
    rows = [{"decision": "ACCEPT", "robot_correct": False, "initial_correct": None, "final_correct": False},
            {"decision": "VERIFY", "robot_correct": False, "initial_correct": None, "final_correct": True},
            {"decision": "ACCEPT", "robot_correct": True, "initial_correct": False, "final_correct": True},
            {"decision": "VERIFY", "robot_correct": True, "initial_correct": False, "final_correct": True}]
    m = metrics(rows)
    assert m["over_reliance"] == 0.5 and m["under_reliance"] == 0.5 and m["appropriate_reliance"] == 0.5
    assert m["rair"] == 0.5 and m["task_success"] == 0.75