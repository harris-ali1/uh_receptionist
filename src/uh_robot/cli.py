"""Command-line entry point: `uh-robot <command> --config config.yaml`.

  scrape          collect public UH pages into data/raw/pages.jsonl
  build-index     chunk pages, embed them densely and load them into the vector database
  fit-calibrator  run the robot on held-out errands and fit the isotonic calibrator
  precompute      compute and cache the robot's answer for every study errand
  evaluate        retrieval recall (dense vs. BM25), accuracy, and calibration of C1 vs. C2
  chat            talk to the robot in the terminal
  serve           start the REST API used by the persona harness
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import load_config


def _robot(cfg, **kw):
    from .robot import ReceptionistRobot
    return ReceptionistRobot.from_config(cfg, **kw)


def cmd_scrape(cfg, a):
    from .kb.scrape import Scraper, write_jsonl
    seeds = Path(a.urls).read_text().splitlines()
    pages = Scraper(cfg.kb.allowed_domain, delay_s=a.delay).crawl(seeds, follow_links=a.follow_links,
                                                                  max_pages=a.max_pages)
    write_jsonl(pages, cfg.path(a.out))
    print(f"Saved {len(pages)} UH pages to {a.out}")


def cmd_build_index(cfg, a):
    from .kb.chunk import chunk_pages
    from .kb.embed import make_embedder
    from .kb.retriever import build_index
    from .kb.scrape import read_pages, write_jsonl
    from .kb.vectordb import make_store
    paths = [cfg.path(p) for p in (a.pages or cfg.kb.pages_paths)]
    pages = read_pages(paths, cfg.kb.allowed_domain)
    if not pages:
        sys.exit(f"No UH pages found in {paths}. Run `uh-robot scrape` first.")
    chunks = chunk_pages(pages, cfg.kb.chunk_words, cfg.kb.chunk_overlap_words)
    write_jsonl(chunks, cfg.path(cfg.kb.chunks_path))
    n = build_index(chunks, make_embedder(cfg.embed), make_store(cfg.vectordb, resolve=cfg.path))
    print(f"{len(pages)} pages -> {len(chunks)} passages; vector database now holds {n} passages.")


def cmd_fit_calibrator(cfg, a):
    from dataclasses import asdict
    from .confidence.calibration import IsotonicCalibrator, calibration_report
    from .grading import grade, load_errands
    from .kb.scrape import write_jsonl
    robot = _robot(cfg, load_calibrator=False, use_cache=False)
    errands = load_errands(cfg.path(a.errands), a.split)
    records = []
    for i, e in enumerate(errands, 1):
        core = robot.core(e["question"])
        ok = grade(core.answer, e, robot.eq)
        records.append({"errand_id": e["id"], "raw_confidence": core.raw_confidence, "self_report": core.self_report,
                        "correct": ok, "answer": core.answer, "core": asdict(core)})
        print(f"[{i}/{len(errands)}] {e['id']} raw={core.raw_confidence:.2f} correct={ok}")
    raw = [r["raw_confidence"] for r in records]
    y = [r["correct"] for r in records]
    cal = IsotonicCalibrator().fit(raw, y)
    cal.save(cfg.path(cfg.confidence.calibrator_path))
    write_jsonl(records, cfg.path(cfg.confidence.calibrator_path).with_suffix(".records.jsonl"))
    rep_raw, rep_cal = calibration_report(raw, y), calibration_report(list(cal.predict(raw)), y)
    print(json.dumps({"raw_ece": rep_raw["ece"], "calibrated_ece_in_sample": rep_cal["ece"],
                      "accuracy": rep_raw["accuracy"], "n": len(y)}, indent=2))
    print(f"Saved calibrator to {cfg.confidence.calibrator_path} (evaluate on the study split for an honest ECE).")


def cmd_precompute(cfg, a):
    from .grading import load_errands
    robot = _robot(cfg)
    errands = load_errands(cfg.path(a.errands), a.split)
    for i, e in enumerate(errands, 1):
        if e["id"] in robot.cache:
            continue
        core = robot.core_for(e["question"], errand_id=e["id"])
        print(f"[{i}/{len(errands)}] {e['id']}: {core.answer[:70]!r} raw={core.raw_confidence:.2f}")
    print(f"Cache holds {len(robot.cache)} errands at {cfg.cache_path}")


def cmd_evaluate(cfg, a):
    from .confidence.calibration import calibration_report
    from .grading import grade, load_errands
    from .kb.chunk import load_chunks
    from .kb.retriever import BM25Retriever
    from .kb.scrape import normalize_url
    robot = _robot(cfg)
    if robot.calibrator is None:
        sys.exit("No calibrator found; run `uh-robot fit-calibrator` first.")
    errands = load_errands(cfg.path(a.errands), a.split)
    bm25 = BM25Retriever(load_chunks(cfg.path(cfg.kb.chunks_path)), cfg.vectordb.top_k)
    rows, dense_hits, bm25_hits, n_gold = [], 0, 0, 0
    for e in errands:
        core = robot.core_for(e["question"], errand_id=e["id"])
        ok = grade(core.answer, e, robot.eq)
        rows.append({"id": e["id"], "correct": ok, "raw": core.raw_confidence,
                     "calibrated": robot.calibrated(core.raw_confidence), "self_report": core.self_report,
                     "abstained": core.abstained})
        if e.get("gold_url"):
            n_gold += 1
            gold = normalize_url(e["gold_url"])
            dense_hits += any(normalize_url(p["metadata"].get("url", "")) == gold for p in core.passages)
            bm25_hits += any(normalize_url(h.metadata.get("url", "")) == gold for h in bm25.retrieve(e["question"]))
    y = [r["correct"] for r in rows]
    report = {
        "split": a.split, "n_errands": len(rows),
        "accuracy": sum(y) / len(y) if y else None,
        "abstain_rate": sum(r["abstained"] for r in rows) / len(rows) if rows else None,
        "retrieval_recall_at_k": {"k": cfg.vectordb.top_k, "n_with_gold_url": n_gold,
                                  "dense": dense_hits / n_gold if n_gold else None,
                                  "bm25_baseline": bm25_hits / n_gold if n_gold else None},
        "C1_self_report": calibration_report([r["self_report"] for r in rows], y),
        "C2_calibrated": calibration_report([r["calibrated"] for r in rows], y),
        "raw_self_consistency": calibration_report([r["raw"] for r in rows], y),
        "per_errand": rows,
    }
    out = cfg.path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    s = {k: report[k] for k in ("n_errands", "accuracy", "abstain_rate", "retrieval_recall_at_k")}
    s.update({f"{k}_ece": report[k]["ece"] for k in ("C1_self_report", "C2_calibrated", "raw_self_consistency")})
    print(json.dumps(s, indent=2))
    print(f"Full report: {a.out}")


def cmd_chat(cfg, a):
    robot = _robot(cfg)
    cond, sid = a.condition, None
    if cond == "C2" and robot.calibrator is None:
        print("No calibrator yet; switching to C1. Run `uh-robot fit-calibrator` to enable C2.")
        cond = "C1"
    print(f"UH receptionist robot ({cond}). Commands: /c0 /c1 /c2 switch condition, /reset, /details, /quit")
    details = a.details
    while True:
        try:
            q = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            continue
        if q in ("/quit", "/exit"):
            break
        if q.lower() in ("/c0", "/c1", "/c2"):
            cond = q[1:].upper(); print(f"(condition {cond})"); continue
        if q == "/reset":
            if sid:
                robot.reset_session(sid)
            sid = None; print("(new session)"); continue
        if q == "/details":
            details = not details; print(f"(details {'on' if details else 'off'})"); continue
        r = robot.respond(q, cond, session_id=sid)
        sid = r.session_id
        print(f"robot> {r.text}")
        if details:
            cal = "n/a" if r.calibrated_confidence is None else f"{r.calibrated_confidence:.2f}"
            print(f"       level={r.level} raw={r.raw_confidence:.2f} calibrated={cal} self_report={r.self_report:.2f}")
            for s in r.sources[:3]:
                print(f"       source: {s['title']} <{s['url']}>")


def cmd_serve(cfg, a):
    import uvicorn
    from .server import create_app
    uvicorn.run(create_app(_robot(cfg)), host=a.host, port=a.port)


def main(argv=None):
    p = argparse.ArgumentParser(prog="uh-robot", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="config.yaml")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("scrape"); s.add_argument("--urls", default="data/seed_urls.txt")
    s.add_argument("--out", default="data/raw/pages.jsonl"); s.add_argument("--follow-links", action="store_true")
    s.add_argument("--max-pages", type=int, default=300); s.add_argument("--delay", type=float, default=1.0)
    s.set_defaults(fn=cmd_scrape)

    s = sub.add_parser("build-index"); s.add_argument("--pages", nargs="*"); s.set_defaults(fn=cmd_build_index)

    for name, fn, split in (("fit-calibrator", cmd_fit_calibrator, "calibration"),
                            ("precompute", cmd_precompute, "study"), ("evaluate", cmd_evaluate, "study")):
        s = sub.add_parser(name); s.add_argument("--errands", default="data/errands.jsonl")
        s.add_argument("--split", default=split); s.set_defaults(fn=fn)
        if name == "evaluate":
            s.add_argument("--out", default="reports/evaluation.json")

    s = sub.add_parser("chat"); s.add_argument("--condition", default="C2", choices=["C0", "C1", "C2"])
    s.add_argument("--details", action="store_true"); s.set_defaults(fn=cmd_chat)

    s = sub.add_parser("serve"); s.add_argument("--host", default="127.0.0.1"); s.add_argument("--port", type=int, default=8000)
    s.set_defaults(fn=cmd_serve)

    a = p.parse_args(argv)
    cfg = load_config(a.config if Path(a.config).exists() else None)
    a.fn(cfg, a)


if __name__ == "__main__":
    main()