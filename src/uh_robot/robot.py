"""The UH receptionist robot: dense retrieval -> LLM answer -> self-consistency -> isotonic calibration -> speech."""
from __future__ import annotations

import threading
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

from .cache import AnswerCache
from .confidence.calibration import IsotonicCalibrator
from .confidence.consistency import self_consistency
from .confidence.equivalence import Equivalence, is_abstention, make_equivalence
from .confidence.self_report import parse_self_report
from .config import Config
from .express import CONDITIONS, render
from .kb.embed import make_embedder
from .kb.retriever import DenseRetriever
from .kb.vectordb import make_store
from .llm import ChatModel, make_llm
from .prompts import answer_messages, self_report_messages


@dataclass
class CoreAnswer:
    """Everything that does NOT depend on the condition; computed once per question (or errand)."""
    question: str
    answer: str
    abstained: bool
    raw_confidence: float                 # self-consistency share
    self_report: float                    # LLM's own rating, 0-1 (C1)
    self_report_raw: str
    samples: list[str] = field(default_factory=list)
    cluster_sizes: list[int] = field(default_factory=list)
    passages: list[dict] = field(default_factory=list)


@dataclass
class RobotReply:
    condition: str
    text: str                             # cue + spoken words, as shown in the transcript
    spoken: str
    cue: str
    level: str
    answer: str
    abstained: bool
    raw_confidence: float
    calibrated_confidence: Optional[float]
    self_report: float
    stated_probability: Optional[float]
    sources: list[dict]
    session_id: str
    errand_id: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


class ReceptionistRobot:
    def __init__(self, cfg: Config, retriever, llm: ChatModel, equivalence: Equivalence,
                 calibrator: Optional[IsotonicCalibrator] = None, cache: Optional[AnswerCache] = None):
        self.cfg, self.retriever, self.llm, self.eq = cfg, retriever, llm, equivalence
        self.calibrator, self.cache = calibrator, cache
        self.sessions: dict[str, list[tuple[str, str]]] = {}
        self._errand_locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_config(cls, cfg: Config, load_calibrator: bool = True, use_cache: bool = True) -> "ReceptionistRobot":
        embedder = make_embedder(cfg.embed)
        store = make_store(cfg.vectordb, resolve=cfg.path)
        if store.count() == 0:
            raise RuntimeError("The vector database is empty. Run `uh-robot build-index` first.")
        retriever = DenseRetriever(embedder, store, cfg.vectordb.top_k)
        calibrator = None
        cal_path = cfg.path(cfg.confidence.calibrator_path)
        if load_calibrator and Path(cal_path).exists():
            calibrator = IsotonicCalibrator.load(cal_path)
        cache = AnswerCache(cfg.path(cfg.cache_path)) if use_cache else None
        return cls(cfg, retriever, make_llm(cfg.llm), make_equivalence(cfg.confidence), calibrator, cache)

    # ------------------------------------------------------------------ condition-independent core
    def _retrieval_query(self, question: str, history: list[tuple[str, str]]) -> str:
        # Short follow-ups ("and what time does it close?") need the previous question for retrieval.
        if history and len(question.split()) < 9:
            return f"{history[-1][0]} {question}"
        return question

    def core(self, question: str, history: Optional[list[tuple[str, str]]] = None) -> CoreAnswer:
        history = history or []
        c, l = self.cfg.confidence, self.cfg.llm
        hits = self.retriever.retrieve(self._retrieval_query(question, history))
        msgs = answer_messages(question, hits, history)
        samples = self.llm.sample(msgs, n=c.k_samples, temperature=l.temperature_sample, max_tokens=l.max_tokens)
        sc = self_consistency(question, samples, self.eq)
        answer = sc.answer
        abstained = is_abstention(answer) or not answer
        raw_report = self.llm.chat(self_report_messages(msgs, answer), temperature=0.0, max_tokens=l.max_tokens)
        report = parse_self_report(raw_report)
        return CoreAnswer(question=question, answer=answer, abstained=abstained, raw_confidence=sc.raw_confidence,
                          self_report=c.self_report_default if report is None else report,
                          self_report_raw=raw_report, samples=sc.samples, cluster_sizes=sc.cluster_sizes,
                          passages=[h.to_dict() for h in hits])

    def core_for(self, question: str, errand_id: Optional[str] = None,
                 history: Optional[list[tuple[str, str]]] = None) -> CoreAnswer:
        """Reuse the cached core answer for an errand so every condition and persona hears the same answer."""
        if not errand_id or self.cache is None:
            return self.core(question, history)
        with self._locks_guard:
            lock = self._errand_locks.setdefault(errand_id, threading.Lock())
        with lock:                       # two sessions asking about one errand must not compute two answers
            cached = self.cache.get(errand_id)
            if cached is not None:
                return CoreAnswer(**cached)
            core = self.core(question, history)
            self.cache.put(errand_id, asdict(core))
            return core

    def calibrated(self, raw: float) -> Optional[float]:
        return self.calibrator(raw) if self.calibrator is not None else None

    # ------------------------------------------------------------------ conversation
    def respond(self, question: str, condition: str = "C2", session_id: Optional[str] = None,
                errand_id: Optional[str] = None) -> RobotReply:
        if condition not in CONDITIONS:
            raise ValueError(f"condition must be one of {CONDITIONS}")
        session_id = session_id or uuid.uuid4().hex[:12]
        history = self.sessions.setdefault(session_id, [])
        # A follow-up inside an errand is answered fresh (it is a different question), using the history.
        core = self.core_for(question, errand_id if not history else None, history)
        p_cal = self.calibrated(core.raw_confidence)
        r = render(core.answer, condition, calibrated_p=p_cal, self_report=core.self_report,
                   abstained=core.abstained, high=self.cfg.confidence.high_threshold,
                   medium=self.cfg.confidence.medium_threshold)
        history.append((question, r.spoken))
        del history[:-2]
        sources = []
        for p in core.passages:
            s = {"url": p["metadata"].get("url", ""), "title": p["metadata"].get("title", "")}
            if s not in sources:
                sources.append(s)
        return RobotReply(condition=condition, text=r.text, spoken=r.spoken, cue=r.cue, level=r.level,
                          answer=core.answer, abstained=core.abstained, raw_confidence=core.raw_confidence,
                          calibrated_confidence=p_cal, self_report=core.self_report,
                          stated_probability=r.stated_probability, sources=sources, session_id=session_id,
                          errand_id=errand_id)

    def reset_session(self, session_id: str) -> None:
        self.sessions.pop(session_id, None)