"""Configuration for the UH receptionist robot, loaded from config.yaml."""
from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Optional

import yaml


@dataclass
class KBConfig:
    allowed_domain: str = "uh.edu"            # only University of Houston pages are ingested
    pages_paths: list = field(default_factory=lambda: ["data/raw/pages.jsonl", "data/seed_kb/uh_seed_pages.jsonl"])
    chunks_path: str = "data/processed/chunks.jsonl"
    chunk_words: int = 220                    # ~300 tokens
    chunk_overlap_words: int = 40


@dataclass
class EmbedConfig:
    backend: str = "sentence-transformers"
    model: str = "BAAI/bge-base-en-v1.5"
    # BGE models expect this prefix on queries (not on passages)
    query_instruction: str = "Represent this sentence for searching relevant passages: "
    device: Optional[str] = None
    batch_size: int = 32


@dataclass
class VectorDBConfig:
    backend: str = "chroma"                   # "chroma" or "numpy" (exact search, no extra dependency)
    path: str = "index/chroma"
    collection: str = "uh_kb"
    top_k: int = 5


@dataclass
class LLMConfig:
    # Any OpenAI-compatible chat endpoint: Ollama, vLLM, llama.cpp server, LM Studio ...
    base_url: str = "http://localhost:11434/v1"
    model: str = "llama3.1:8b"
    api_key: str = "ollama"
    temperature_answer: float = 0.0
    temperature_sample: float = 0.7
    max_tokens: int = 120
    timeout_s: float = 60.0
    batch_n: bool = False                     # True if the server honours "n" (vLLM does; Ollama does not)
    seed: Optional[int] = None
    api_key_env: str = ""                     # read the key from this environment variable instead of api_key
    requests_per_minute: float = 0            # space requests out for rate-limited hosted APIs; 0 = no limit
    extra: dict = field(default_factory=dict) # extra request fields, e.g. {"reasoning_effort": "none"}


@dataclass
class ConfidenceConfig:
    k_samples: int = 10
    equivalence: str = "nli"                  # "nli" (bidirectional entailment) or "lexical" (offline fallback)
    nli_model: str = "cross-encoder/nli-deberta-v3-base"
    calibrator_path: str = "models/isotonic.joblib"
    high_threshold: float = 0.8
    medium_threshold: float = 0.5
    self_report_default: float = 0.5          # used when the C1 self-report cannot be parsed


@dataclass
class Config:
    kb: KBConfig = field(default_factory=KBConfig)
    embed: EmbedConfig = field(default_factory=EmbedConfig)
    vectordb: VectorDBConfig = field(default_factory=VectorDBConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    confidence: ConfidenceConfig = field(default_factory=ConfidenceConfig)
    cache_path: str = "cache/answers.jsonl"
    base_dir: str = "."

    def path(self, p: str) -> Path:
        """Resolve a config path relative to the config file's folder."""
        q = Path(p)
        return q if q.is_absolute() else Path(self.base_dir) / q


def _fill(dc_type, data: dict):
    obj = dc_type()
    for f in fields(dc_type):
        if f.name in data:
            cur = getattr(obj, f.name)
            val = data[f.name]
            setattr(obj, f.name, _fill(type(cur), val) if is_dataclass(cur) and isinstance(val, dict) else val)
    return obj


def load_config(path: Optional[str] = None, overrides: Optional[dict[str, Any]] = None) -> Config:
    data: dict = {}
    base = "."
    if path:
        p = Path(path)
        data = yaml.safe_load(p.read_text()) or {}
        base = str(p.resolve().parent)
    cfg = _fill(Config, data)
    cfg.base_dir = base
    for dotted, value in (overrides or {}).items():
        section, _, key = dotted.partition(".")
        setattr(getattr(cfg, section), key, value)
    return cfg