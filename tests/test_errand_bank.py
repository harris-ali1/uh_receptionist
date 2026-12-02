"""The errand bank and the checker that ties each gold answer to a scraped UH page."""
import importlib.util
from pathlib import Path

from uh_robot.grading import grade, load_errands
from uh_robot.kb.scrape import normalize_url

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("check_errands", ROOT / "scripts/check_errands.py")
check_errands = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check_errands)


def test_normalize_url_ignores_www_index_and_slashes():
    a = normalize_url("https://www.uh.edu/caps/about/contact/index.php")
    assert a == normalize_url("http://uh.edu/caps/about/contact/") == normalize_url("https://uh.edu/caps/about/contact")
    assert normalize_url("https://www.uh.edu/wellness/about_us/office-locations-and-hours/index") == \
        normalize_url("https://uh.edu/wellness/about_us/office-locations-and-hours/")
    assert normalize_url("https://www.uh.edu/graduate-school/contact-us/index1.php").endswith("index1.php")


def test_errand_bank_is_well_formed():
    errands = load_errands(ROOT / "data/errands.jsonl")
    ids = [e["id"] for e in errands]
    assert len(ids) == len(set(ids))
    assert all(e.get(k) for e in errands for k in check_errands.REQUIRED)
    assert sum(e["split"] == "calibration" for e in errands) >= 20
    assert sum(e["split"] == "study" for e in errands) >= 40


def test_every_gold_answer_passes_its_own_grade():
    for e in load_errands(ROOT / "data/errands.jsonl"):
        assert grade(e["gold_answer"], e), e["id"]


def test_checker_passes_backed_answers_and_flags_unbacked_ones():
    url = "https://www.uh.edu/writing-center/about-us/location/"
    e = {"id": "X1", "split": "study", "question": "What room is the Writing Center in?", "goal": "g",
         "gold_answer": "Room 228.", "must_include": [["228"]], "gold_url": url}
    good = [{"url": "https://uh.edu/writing-center/about-us/location/index.php", "title": "Location",
             "text": "Classroom and Business Building, Room 228\nFriday 9am-5pm"}]
    bad = [{**good[0], "text": "Classroom and Business Building, Room 230"}]
    assert check_errands.check([e], good) == []
    assert any("none of" in msg for _, msg in check_errands.check([e], bad))
    assert any("not scraped" in msg for _, msg in check_errands.check([e], []))
    assert any("used 2 times" in msg for _, msg in check_errands.check([e, e], good))