"""Robot LLM client: retries on rate limits, fails fast on bad requests, reads the key from the environment."""
import json

import pytest

from uh_robot import llm as L
from uh_robot.config import load_config


class _Resp:
    def __init__(self, status, payload=None, headers=None):
        self.status_code, self._p, self.headers = status, payload or {}, headers or {}
        self.ok, self.text = 200 <= status < 300, json.dumps(self._p)

    def json(self):
        return self._p


@pytest.fixture()
def stub(monkeypatch):
    queue, sleeps = [], []
    monkeypatch.setattr(L.requests.Session, "post", lambda self, url, json=None, timeout=None: queue.pop(0))
    monkeypatch.setattr(L.time, "sleep", lambda s: sleeps.append(s))
    return queue, sleeps


def _ok(text):
    return _Resp(200, {"choices": [{"message": {"content": text}}]})


def test_retries_rate_limit_then_succeeds(stub):
    queue, sleeps = stub
    queue += [_Resp(429, headers={"Retry-After": "7"}), _Resp(503), _ok(" Room 228. ")]
    m = L.OpenAICompatibleLLM("http://x/v1", "m", "k")
    assert m.chat([{"role": "user", "content": "q"}]) == "Room 228."
    assert sleeps[0] == 7.0 and len(sleeps) == 2


def test_bad_request_fails_fast(stub):
    queue, sleeps = stub
    queue.append(_Resp(400, {"error": "bad model"}))
    with pytest.raises(RuntimeError, match="400"):
        L.OpenAICompatibleLLM("http://x/v1", "m", "k").chat([{"role": "user", "content": "q"}])
    assert sleeps == []


def test_requests_are_spaced_and_extra_fields_sent(monkeypatch):
    sent, sleeps, clock = [], [], [100.0]
    monkeypatch.setattr(L.requests.Session, "post",
                        lambda self, url, json=None, timeout=None: sent.append(json) or _ok("a"))
    monkeypatch.setattr(L.time, "sleep", lambda s: sleeps.append(s))
    monkeypatch.setattr(L.time, "monotonic", lambda: clock[0])
    m = L.OpenAICompatibleLLM("http://x/v1", "m", "k", requests_per_minute=30, extra={"reasoning_effort": "none"})
    assert m.sample([{"role": "user", "content": "q"}], n=3, temperature=0.7) == ["a", "a", "a"]
    assert sleeps == [2.0, 4.0]                          # 30/min -> one request every 2 s
    assert all(p["reasoning_effort"] == "none" for p in sent)


def test_key_comes_from_environment(monkeypatch):
    cfg = load_config().llm
    cfg.api_key_env = "ROBOT_TEST_KEY"
    monkeypatch.delenv("ROBOT_TEST_KEY", raising=False)
    with pytest.raises(RuntimeError, match="ROBOT_TEST_KEY"):
        L.make_llm(cfg)
    monkeypatch.setenv("ROBOT_TEST_KEY", "sk-1")
    assert L.make_llm(cfg).session.headers["Authorization"] == "Bearer sk-1"