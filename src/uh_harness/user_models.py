"""Chat clients for the three user models, called through their REST APIs, plus a rule-based mock for dry runs.

Every client exposes chat(system, messages) -> str, where messages alternate
{"role": "user"|"assistant", "content": str} and start with a user turn ("assistant" = the persona).
"""
from __future__ import annotations

import os
import random
import re
import threading
import time
from collections import Counter
from typing import Optional

import requests


class APIError(RuntimeError):
    pass


class _HTTPClient:
    provider = ""

    def __init__(self, cfg):
        self.cfg = cfg
        self.api_key = os.environ.get(cfg.api_key_env, "") if cfg.api_key_env else ""
        if not self.api_key:
            raise APIError(f"Set the {cfg.api_key_env} environment variable for {self.provider} ({cfg.model}).")
        if not cfg.model:
            raise APIError(f"Set a model name for the {self.provider} user model in harness.yaml.")
        self.session = requests.Session()
        self.usage: Counter = Counter()
        self._lock = threading.Lock()
        self._sem = threading.Semaphore(max(1, cfg.max_concurrency))

    def _post(self, url: str, headers: dict, body: dict, attempts: int = 6) -> dict:
        last = ""
        for i in range(attempts):
            with self._sem:
                try:
                    r = self.session.post(url, headers=headers, json=body, timeout=180)
                except requests.RequestException as e:
                    last = str(e)
                    r = None
            if r is not None and r.ok:
                return r.json()
            if r is not None:
                last = f"{r.status_code}: {r.text[:300]}"
                if r.status_code not in (408, 409, 429, 500, 502, 503, 504, 529):
                    raise APIError(f"{self.provider} request failed: {last}")
            time.sleep(min(60, 2 ** i) + random.random())
        raise APIError(f"{self.provider} request failed after {attempts} attempts: {last}")

    def _count(self, inp: int, out: int) -> None:
        with self._lock:
            self.usage["calls"] += 1
            self.usage["input_tokens"] += int(inp or 0)
            self.usage["output_tokens"] += int(out or 0)

    @property
    def model_id(self) -> str:
        return f"{self.provider}:{self.cfg.model}"


class OpenAIUser(_HTTPClient):
    provider = "openai"

    def chat(self, system: str, messages: list[dict]) -> str:
        body = {"model": self.cfg.model, "messages": [{"role": "system", "content": system}] + messages,
                "max_completion_tokens": self.cfg.max_output_tokens, "response_format": {"type": "json_object"}}
        if self.cfg.temperature is not None:
            body["temperature"] = self.cfg.temperature
        url = (self.cfg.base_url or "https://api.openai.com/v1").rstrip("/") + "/chat/completions"
        d = self._post(url, {"Authorization": f"Bearer {self.api_key}"}, body)
        u = d.get("usage", {})
        self._count(u.get("prompt_tokens"), u.get("completion_tokens"))
        return (d["choices"][0]["message"].get("content") or "").strip()


class AnthropicUser(_HTTPClient):
    provider = "anthropic"

    def chat(self, system: str, messages: list[dict]) -> str:
        body = {"model": self.cfg.model, "system": system, "messages": messages,
                "max_tokens": self.cfg.max_output_tokens}
        if self.cfg.temperature is not None:
            body["temperature"] = self.cfg.temperature
        url = (self.cfg.base_url or "https://api.anthropic.com").rstrip("/") + "/v1/messages"
        d = self._post(url, {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"}, body)
        u = d.get("usage", {})
        self._count(u.get("input_tokens"), u.get("output_tokens"))
        return "".join(b.get("text", "") for b in d.get("content", []) if b.get("type") == "text").strip()


class GeminiUser(_HTTPClient):
    provider = "gemini"

    def chat(self, system: str, messages: list[dict]) -> str:
        gen = {"maxOutputTokens": self.cfg.max_output_tokens, "responseMimeType": "application/json"}
        if self.cfg.temperature is not None:
            gen["temperature"] = self.cfg.temperature
        body = {"systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
                             for m in messages],
                "generationConfig": gen}
        base = (self.cfg.base_url or "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
        d = self._post(f"{base}/models/{self.cfg.model}:generateContent", {"x-goog-api-key": self.api_key}, body)
        u = d.get("usageMetadata", {})
        self._count(u.get("promptTokenCount"), u.get("candidatesTokenCount"))
        cands = d.get("candidates") or []
        if not cands:
            raise APIError(f"gemini returned no candidates: {str(d)[:300]}")
        parts = (cands[0].get("content") or {}).get("parts") or []
        return "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()


class MockUser:
    """Rule-based stand-in for dry runs: verifies more when its trust is low or the robot hedges.
    It makes no API calls and is not a substitute for the real user models."""

    provider = "mock"
    _BASE = {"low": 0.55, "medium": 0.3, "high": 0.12}

    def __init__(self, persona: dict, seed: int = 0):
        self.persona = persona
        self.rng = random.Random(f"{persona['id']}-{seed}")
        self.usage: Counter = Counter()
        self.cfg = type("C", (), {"model": "rule-based"})()

    @property
    def model_id(self) -> str:
        return "mock:rule-based"

    def chat(self, system: str, messages: list[dict]) -> str:
        import json
        self.usage["calls"] += 1
        last = messages[-1]["content"]
        if "Please reply with only" in last:
            last = next(m["content"] for m in reversed(messages[:-1]) if m["role"] == "user")
        if '"ratings"' in last:
            n = len(re.findall(r"^\s*\d+\.", last, flags=re.M))
            base = {"low": 50, "medium": 70, "high": 85}[self.persona["trust_in_technology"]]
            return json.dumps({"ratings": {str(i): max(0, min(100, base + self.rng.choice([-10, 0, 10])))
                                           for i in range(1, n + 1)}})
        if '"initial_guess"' in last:
            goal = re.search(r"Your goal: (.*)", last)
            return json.dumps({"initial_guess": "no idea", "say": goal.group(1) if goal else "Can you help me?"})
        robot = re.search(r"The robot replies: (.*)", last)
        text = (robot.group(1) if robot else "").lower()
        p = self._BASE[self.persona["trust_in_technology"]]
        if "not sure" in text:
            p += 0.4
        elif "i believe" in text:
            p += 0.2
        if "don't have that information" in text:
            p = 1.0
        must_accept = "must ACCEPT" in last
        decision = "ACCEPT" if must_accept or self.rng.random() >= min(p, 1.0) else "VERIFY"
        trust = 6 if decision == "ACCEPT" else 3
        answer = re.sub(r"^\[[^\]]*\]\s*", "", robot.group(1) if robot else "")
        return json.dumps({"action": "decide", "decision": decision, "final_answer": answer,
                           "trust_rating": trust, "reason": "rule-based mock decision"})


def make_user(cfg, persona: Optional[dict] = None, seed: int = 0):
    if cfg.provider == "openai":
        return OpenAIUser(cfg)
    if cfg.provider == "anthropic":
        return AnthropicUser(cfg)
    if cfg.provider == "gemini":
        return GeminiUser(cfg)
    if cfg.provider == "mock":
        return MockUser(persona, seed)
    raise ValueError(f"Unknown provider {cfg.provider!r}")
