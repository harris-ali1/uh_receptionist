"""Check the errand bank against the scraped UH pages before calibrating.

For every errand it confirms that the gold_url page was scraped and that each must_include group has at
least one alternative that appears in that page's text, so every gold answer is backed by the knowledge base.
It also reports duplicate ids, missing fields and the calibration/study split.

    python scripts/check_errands.py                      # uses config.yaml's pages_paths
    python scripts/check_errands.py --pages data/raw/pages.jsonl data/seed_kb/uh_seed_pages.jsonl

Exit code 0 means every errand passed; 1 means at least one needs fixing (listed in the output).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uh_robot.config import load_config  # noqa: E402
from uh_robot.grading import _norm, load_errands  # noqa: E402
from uh_robot.kb.scrape import normalize_url, read_pages  # noqa: E402

REQUIRED = ("id", "split", "question", "gold_answer", "must_include", "gold_url", "goal")


def check(errands: list[dict], pages: list[dict]) -> list[tuple[str, str]]:
    by_url = {normalize_url(p["url"]): p for p in pages}
    problems: list[tuple[str, str]] = []
    for eid, n in Counter(e.get("id") for e in errands).items():
        if n > 1:
            problems.append((str(eid), f"id used {n} times"))
    for e in errands:
        eid = e.get("id", "?")
        missing = [k for k in REQUIRED if not e.get(k)]
        if missing:
            problems.append((eid, f"missing {', '.join(missing)}"))
        if e.get("split") not in ("calibration", "study"):
            problems.append((eid, f"split must be calibration or study, not {e.get('split')!r}"))
        page = by_url.get(normalize_url(e.get("gold_url", "")))
        if page is None:
            problems.append((eid, f"gold_url was not scraped: {e.get('gold_url')}"))
            continue
        text = f" {_norm(page.get('title', '') + ' ' + page['text'])} "
        for group in e.get("must_include") or []:
            if not any(_norm(alt) and _norm(alt) in text for alt in group):
                problems.append((eid, f"none of {group} appears on {e['gold_url']}"))
    return problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--errands", default=str(ROOT / "data/errands.jsonl"))
    ap.add_argument("--pages", nargs="*", help="page JSONL files (default: config.yaml kb.pages_paths)")
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    a = ap.parse_args(argv)

    cfg = load_config(a.config if Path(a.config).exists() else None)
    paths = a.pages or [str(cfg.path(p)) for p in cfg.kb.pages_paths]
    pages = read_pages(paths, cfg.kb.allowed_domain)
    errands = load_errands(a.errands)
    problems = check(errands, pages)

    splits = Counter(e.get("split") for e in errands)
    bad = sorted({p[0] for p in problems})
    print(f"{len(errands)} errands ({dict(splits)}), {len(pages)} pages loaded from {len(paths)} file(s)")
    print(f"{len(errands) - len(bad)} passed, {len(bad)} need fixing")
    for eid, msg in problems:
        print(f"  {eid}: {msg}")
    unscraped = sorted({e["gold_url"] for e in errands if e.get("gold_url")
                        and normalize_url(e["gold_url"]) not in {normalize_url(p["url"]) for p in pages}})
    if unscraped:
        print("\nPages the errands need that are not in the knowledge base yet:")
        for u in unscraped:
            print(f"  {u}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())