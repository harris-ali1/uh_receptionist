"""`uh-harness` command line.

  run      run persona x condition sessions against the robot (resumes where it left off)
  analyze  compute reliance, trust and calibration measures from saved sessions
  show     print one session's transcript
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_harness_config


def _csv(s):
    return [x.strip() for x in s.split(",") if x.strip()] if s else None


def cmd_run(cfg, a):
    from .runner import run_all
    res = run_all(cfg, persona_ids=_csv(a.personas), models=_csv(a.models), conditions=_csv(a.conditions),
                  max_errands=a.max_errands, mock=a.mock)
    print(f"Completed {res['completed']} sessions; failed: {res['failed'] or 'none'}")


def cmd_analyze(cfg, a):
    from .analysis import analyze, summary_table, write_episodes_csv
    results = cfg.path(a.results or cfg.output_dir)
    report = analyze(results, n_boot=a.n_boot)
    out = cfg.path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    n = write_episodes_csv(results, out.with_name("episodes.csv"))
    print(summary_table(report))
    print(f"\nReport: {a.out}   Episodes ({n} rows): {out.with_name('episodes.csv')}")


def cmd_show(cfg, a):
    p = cfg.path(a.results or cfg.output_dir) / "sessions" / f"{a.session}.json"
    s = json.loads(p.read_text(encoding="utf-8"))
    for m in s["transcript"]:
        who = {"system": "SYSTEM", "user": "HARNESS", "assistant": s["persona_id"]}[m["role"]]
        print(f"--- {who}\n{m['content']}\n")
    print(f"points={s['points']}/{s['n_errands']} verifications={s['verifications']} TPS-HRI={s['tps_hri']}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="uh-harness", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="harness.yaml")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("run")
    s.add_argument("--personas", help="comma-separated persona ids, e.g. GEM01,GPT05")
    s.add_argument("--models", help="comma-separated user models: Gemini,ChatGPT,Claude")
    s.add_argument("--conditions", help="comma-separated subset of C0,C1,C2")
    s.add_argument("--max-errands", type=int, help="fewer errands per session (pilots)")
    s.add_argument("--mock", action="store_true", help="rule-based users, no API calls (dry run)")
    s.set_defaults(fn=cmd_run)
    s = sub.add_parser("analyze"); s.add_argument("--results"); s.add_argument("--out", default="reports/harness_summary.json")
    s.add_argument("--n-boot", type=int, default=2000); s.set_defaults(fn=cmd_analyze)
    s = sub.add_parser("show"); s.add_argument("session", help="e.g. GEM01-C2"); s.add_argument("--results")
    s.set_defaults(fn=cmd_show)
    a = p.parse_args(argv)
    a.fn(load_harness_config(a.config if Path(a.config).exists() else None), a)


if __name__ == "__main__":
    main()
