"""How the harness reaches the robot: over HTTP (`uh-robot serve`) or in-process."""
from __future__ import annotations

from typing import Optional

import requests


class HTTPRobotClient:
    def __init__(self, url: str = "http://127.0.0.1:8000", timeout_s: float = 600.0):
        self.url, self.timeout_s = url.rstrip("/"), timeout_s
        self.session = requests.Session()
        self.session.trust_env = False      # local server: never route through an HTTP proxy

    def ask(self, question: str, condition: str, session_id: str, errand_id: Optional[str] = None) -> dict:
        r = self.session.post(f"{self.url}/ask", json={"question": question, "condition": condition,
                                                       "session_id": session_id, "errand_id": errand_id},
                              timeout=self.timeout_s)
        if not r.ok:
            raise RuntimeError(f"robot /ask failed ({r.status_code}): {r.text[:300]}")
        return r.json()

    def reset(self, session_id: str) -> None:
        self.session.post(f"{self.url}/reset", json={"session_id": session_id}, timeout=30)

    def health(self) -> dict:
        return self.session.get(f"{self.url}/health", timeout=10).json()


class LocalRobotClient:
    def __init__(self, robot):
        self.robot = robot

    def ask(self, question: str, condition: str, session_id: str, errand_id: Optional[str] = None) -> dict:
        return self.robot.respond(question, condition, session_id=session_id, errand_id=errand_id).to_dict()

    def reset(self, session_id: str) -> None:
        self.robot.reset_session(session_id)

    def health(self) -> dict:
        return {"ok": True, "calibrated": self.robot.calibrator is not None}
