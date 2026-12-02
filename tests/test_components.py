import numpy as np
import pytest

from uh_robot.confidence.calibration import (IsotonicCalibrator, auroc, brier_score,
                                             expected_calibration_error)
from uh_robot.confidence.consistency import self_consistency
from uh_robot.confidence.equivalence import LexicalEquivalence, is_abstention
from uh_robot.confidence.self_report import parse_self_report
from uh_robot.express import level_for, phrase, render
from uh_robot.grading import grade
from uh_robot.kb.bm25 import BM25
from uh_robot.kb.chunk import chunk_page
from uh_robot.kb.scrape import extract_text, is_allowed_host
from uh_robot.kb.vectordb import NumpyStore


def test_only_uh_hosts_allowed():
    assert is_allowed_host("https://www.uh.edu/welcome")
    assert is_allowed_host("https://uh.edu/x")
    assert not is_allowed_host("https://www.utexas.edu/")
    assert not is_allowed_host("https://notuh.edu/")


def test_extract_text_drops_navigation():
    html = """<html><head><title>T</title></head><body><nav><li>Menu</li></nav>
    <main><h1>Welcome Center</h1><p>Home to the Registrar.</p><ul><li>Cougar Card Office</li></ul></main>
    <footer><p>Copyright</p></footer></body></html>"""
    title, text = extract_text(html)
    assert title == "Welcome Center"
    assert "Registrar" in text and "Cougar Card Office" in text
    assert "Menu" not in text and "Copyright" not in text


def test_chunking_keeps_source_and_size():
    page = {"url": "https://www.uh.edu/a", "title": "A page", "text": "\n".join(f"line {i} " + "word " * 30 for i in range(20))}
    chunks = chunk_page(page, chunk_words=100, overlap_words=10)
    assert len(chunks) > 3
    assert all(c["url"] == page["url"] and c["text"].startswith("A page.") for c in chunks)
    assert max(len(c["text"].split()) for c in chunks) <= 100 + 10 + 3


def test_bm25_ranks_keyword_match_first(seed_chunks):
    top = BM25(seed_chunks).search("Cougar Card Office", k=1)[0]
    assert "Cougar Card" in top.text


def test_numpy_store_upsert_and_persist(tmp_path):
    s = NumpyStore(tmp_path)
    v = np.eye(3, dtype=np.float32)
    s.add(["a", "b", "c"], v, ["A", "B", "C"], [{"url": "u"}] * 3)
    s.add(["a"], v[[1]], ["A2"], [{"url": "u2"}])          # upsert
    assert s.count() == 3
    hit = NumpyStore(tmp_path).query(v[1], 2)
    assert {h.id for h in hit} == {"a", "b"}


def test_isotonic_calibration_is_monotone_and_reduces_ece(tmp_path):
    rng = np.random.default_rng(0)
    raw = rng.uniform(0, 1, 400)
    correct = rng.uniform(0, 1, 400) < raw ** 3          # raw score is overconfident
    cal = IsotonicCalibrator().fit(raw, correct)
    p = cal.predict(np.linspace(0, 1, 11))
    assert np.all(np.diff(p) >= -1e-9)
    assert expected_calibration_error(cal.predict(raw), correct) < expected_calibration_error(raw, correct)
    cal.save(tmp_path / "iso.joblib")
    assert IsotonicCalibrator.load(tmp_path / "iso.joblib")(0.5) == pytest.approx(cal(0.5))


def test_metrics():
    assert expected_calibration_error([1.0, 0.0], [1, 0]) == 0.0
    assert brier_score([1.0, 0.0], [1, 0]) == 0.0
    assert auroc([0.9, 0.1], [1, 0]) == 1.0


def test_self_report_parsing():
    assert parse_self_report("85") == 0.85
    assert parse_self_report("I'd say 70%.") == 0.70
    assert parse_self_report("0.9") == 0.9
    assert parse_self_report("very sure") is None


def test_self_consistency_majority_share():
    eq = LexicalEquivalence()
    samples = ["The Registrar is in the Welcome Center."] * 7 + ["The Registrar is in Student Center North."] * 3
    r = self_consistency("Where is the Registrar?", samples, eq)
    assert "Welcome Center" in r.answer and r.raw_confidence == 0.7 and r.cluster_sizes == [7, 3]


def test_express_levels_and_conditions():
    assert level_for(0.85) == "high" and level_for(0.6) == "medium" and level_for(0.2) == "low"
    spoken, cue = phrase("The Writing Center is in CBB.", "medium")
    assert spoken.startswith("I believe the Writing Center") and "double-check" in spoken and "tilts" in cue
    c0 = render("It is in CBB.", "C0", calibrated_p=0.1, self_report=0.1)
    assert c0.level == "high"
    c1 = render("It is in CBB.", "C1", calibrated_p=0.1, self_report=0.95)
    c2 = render("It is in CBB.", "C2", calibrated_p=0.1, self_report=0.95)
    assert c1.level == "high" and c2.level == "low" and "not sure" in c2.spoken
    with pytest.raises(ValueError):
        render("x", "C2", calibrated_p=None, self_report=0.5)


def test_grading():
    e = {"id": "E1", "question": "Where?", "gold_answer": "Welcome Center", "must_include": [["welcome center"]]}
    assert grade("You can get it at the Welcome Center.", e)
    assert not grade("It is in Student Center North.", e)
    assert not grade("I don't have that information.", e)
    assert is_abstention("I don't have that information.")
