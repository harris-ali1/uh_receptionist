import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fakes import FakeLLM, HashingEmbedder  # noqa: E402
from uh_robot.cache import AnswerCache  # noqa: E402
from uh_robot.config import load_config  # noqa: E402
from uh_robot.confidence.equivalence import LexicalEquivalence  # noqa: E402
from uh_robot.kb.chunk import chunk_pages  # noqa: E402
from uh_robot.kb.retriever import DenseRetriever, build_index  # noqa: E402
from uh_robot.kb.scrape import read_pages  # noqa: E402
from uh_robot.kb.vectordb import NumpyStore  # noqa: E402
from uh_robot.robot import ReceptionistRobot  # noqa: E402


@pytest.fixture(scope="session")
def seed_chunks():
    pages = read_pages([ROOT / "data/seed_kb/uh_seed_pages.jsonl"])
    return chunk_pages(pages, chunk_words=60, overlap_words=10)


@pytest.fixture()
def robot(seed_chunks, tmp_path):
    cfg = load_config(str(ROOT / "config.yaml"))
    cfg.confidence.k_samples = 10
    emb = HashingEmbedder()
    store = NumpyStore(tmp_path / "index")
    build_index(seed_chunks, emb, store)
    return ReceptionistRobot(cfg, DenseRetriever(emb, store, 5), FakeLLM(noise=None), LexicalEquivalence(),
                             calibrator=None, cache=AnswerCache(tmp_path / "cache.jsonl"))
