"""Minimal client for any OpenAI-compatible chat-completions server (Ollama, vLLM, llama.cpp, LM Studio)."""
from __future__ import annotations

import os
import threading
import time
from typing import Protocol, Sequence

import requests


class ChatModel(Protocol):
    def chat(self, messages: Sequence[dict], temperature: float = 0.0, max_tokens: int = 120) -> str: ...
    def sample(self, messages: Sequence[dict], n: int, temperature: float, max_tokens: int = 120) -> list[str]: ...


class OpenAICompatibleLLM:
    """Hosted APIs (Gemini, Groq) rate-limit free keys, so requests are spaced to `requests_per_minute`
    and 429/5xx replies are retried with exponential backoff (honouring Retry-After)."""

    def __init__(self, base_url: str, model: str, api_key: str = "none", timeout_s: float = 60.0,
                 batch_n: bool = False, seed: int | None = None, retries: int = 8,
                 requests_per_minute: float = 0, extra: dict | None = None):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.timeout_s, self.batch_n, self.seed, self.retries = model, timeout_s, batch_n, seed, retries
        self.extra = dict(extra or {})
        self._gap = 60.0 / requests_per_minute if requests_per_minute else 0.0
        self._next = 0.0
        self._lock = threading.Lock()
        self.session = requests.Session()
        self.session.headers.update({"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"})

    def _throttle(self) -> None:
        if not self._gap:
            return
        with self._lock:
            now = time.monotonic()
            wait = self._next - now
            self._next = max(now, self._next) + self._gap
        if wait > 0:
            time.sleep(wait)

    def _post(self, payload: dict) -> list[str]:
        payload = {**self.extra, **payload}
        last: str = ""
        for attempt in range(self.retries):
            self._throttle()
            try:
                r = self.session.post(self.url, json=payload, timeout=self.timeout_s)
            except requests.RequestException as e:
                last = str(e)
                time.sleep(min(60, 2 ** attempt))
                continue
            if r.ok:
                try:
                    return [(c.get("message") or {}).get("content", "").strip() for c in r.json()["choices"]]
                except (KeyError, ValueError, TypeError) as e:
                    last = f"unexpected reply: {e}: {r.text[:200]}"
            elif r.status_code == 429 or r.status_code >= 500:
                last = f"{r.status_code}: {r.text[:200]}"
                retry_after = r.headers.get("Retry-After", "")
                time.sleep(float(retry_after) if retry_after.replace(".", "", 1).isdigit()
                           else min(60, 2 ** (attempt + 1)))
                continue
            else:  # 400/401/403/404: retrying will not help (bad key, model name or request)
                raise RuntimeError(f"LLM request to {self.url} failed: {r.status_code}: {r.text[:300]}")
            time.sleep(min(60, 2 ** attempt))
        raise RuntimeError(f"LLM request to {self.url} failed after {self.retries} attempts: {last}")

    def chat(self, messages, temperature: float = 0.0, max_tokens: int = 120) -> str:
        payload = {"model": self.model, "messages": list(messages), "temperature": temperature,
                   "max_tokens": max_tokens, "stream": False}
        if self.seed is not None:
            payload["seed"] = self.seed
        return self._post(payload)[0]

    def sample(self, messages, n: int, temperature: float, max_tokens: int = 120) -> list[str]:
        """Draw n independent answers (used for self-consistency)."""
        if self.batch_n:
            out = self._post({"model": self.model, "messages": list(messages), "temperature": temperature,
                              "max_tokens": max_tokens, "n": n, "stream": False})
            if len(out) >= n:
                return out[:n]
        # Servers such as Ollama ignore "n", so draw one sample per call (no fixed seed so samples differ).
        return [self._post({"model": self.model, "messages": list(messages), "temperature": temperature,
                            "max_tokens": max_tokens, "stream": False})[0] for _ in range(n)]


def make_llm(cfg) -> ChatModel:
    key = cfg.api_key
    if getattr(cfg, "api_key_env", ""):
        key = os.environ.get(cfg.api_key_env, "")
        if not key:
            raise RuntimeError(f"Set the {cfg.api_key_env} environment variable for the robot's LLM ({cfg.model}).")
    return OpenAICompatibleLLM(cfg.base_url, cfg.model, key, cfg.timeout_s, cfg.batch_n, cfg.seed,
                               requests_per_minute=getattr(cfg, "requests_per_minute", 0),
                               extra=getattr(cfg, "extra", None))