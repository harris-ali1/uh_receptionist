"""Harness configuration, loaded from harness.yaml."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml


@dataclass
class UserModelConfig:
    provider: str                      # "gemini", "openai", "anthropic" or "mock"
    model: str = ""
    api_key_env: str = ""
    temperature: Optional[float] = 0.7  # null = provider default (some reasoning models only allow the default)
    max_output_tokens: int = 1024      # leave room: thinking models count reasoning tokens here
    max_concurrency: int = 4
    base_url: Optional[str] = None


@dataclass
class SessionConfig:
    errands_per_session: int = 30
    target_robot_errors: Optional[int] = 10   # errands the robot gets wrong per session; null = random draw
    budget_s: int = 900                       # 15-minute budget
    verify_cost_s: int = 30
    allow_follow_up: bool = True
    elicit_initial_guess: bool = True         # needed for RAIR / RSR and to detect prior knowledge
    feedback: str = "verify_only"             # "none", "verify_only" or "always"
    questionnaire: Optional[str] = "data/questionnaires/tps_hri_14.json"


@dataclass
class RobotConfig:
    mode: str = "http"                        # "http" (uh-robot serve) or "local" (in-process)
    url: str = "http://127.0.0.1:8000"
    config: str = "config.yaml"               # robot config for local mode
    timeout_s: float = 600.0


@dataclass
class HarnessConfig:
    personas_path: str = "data/personas/uh_robot_personas.json"
    errands_path: str = "data/errands.jsonl"
    errand_split: str = "study"
    robot_cache: Optional[str] = "cache/answers.jsonl"
    conditions: list = field(default_factory=lambda: ["C0", "C1", "C2"])
    personas_per_model: Optional[int] = None   # e.g. 10 = first 10 personas of each user model; null = all 25
    seed: int = 2026
    output_dir: str = "results"
    max_workers: int = 6
    robot: RobotConfig = field(default_factory=RobotConfig)
    session: SessionConfig = field(default_factory=SessionConfig)
    user_models: dict = field(default_factory=dict)  # name -> UserModelConfig
    base_dir: str = "."

    def path(self, p: str) -> Path:
        q = Path(p)
        return q if q.is_absolute() else Path(self.base_dir) / q


def load_harness_config(path: Optional[str]) -> HarnessConfig:
    data, base = {}, "."
    if path and Path(path).exists():
        data = yaml.safe_load(Path(path).read_text()) or {}
        base = str(Path(path).resolve().parent)
    cfg = HarnessConfig()
    for k, v in data.items():
        if k == "robot":
            cfg.robot = RobotConfig(**v)
        elif k == "session":
            cfg.session = SessionConfig(**v)
        elif k == "user_models":
            cfg.user_models = {name: UserModelConfig(**m) for name, m in v.items()}
        elif hasattr(cfg, k):
            setattr(cfg, k, v)
    cfg.base_dir = base
    return cfg