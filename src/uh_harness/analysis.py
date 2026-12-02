"""Compute the proposal's measures from saved sessions.

Per condition, per user model x condition and per trust level x condition:
  over-reliance    P(accept | robot wrong)
  under-reliance   P(verify | robot right)
  appropriate      P(accept & right  or  verify & wrong)
  RAIR             P(accept | persona's initial guess wrong, robot right)       (Schemmer et al., 2023)
  RSR              P(final answer correct | initial guess right, robot wrong)
  task success, time cost, trust rating by robot correctness, TPS-HRI.
Contrasts (C2-C0, C2-C1, C1-C0) carry 95% intervals from a bootstrap that resamples personas.
"""
from __future__ import annotations

import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Callable, Optional


def load_sessions(results_dir: str | Path) -> list[dict]:
    d = Path(results_dir) / "sessions"
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(d.glob("*.json"))]


def episodes(sessions: list[dict]) -> list[dict]:
    return [r for s in sessions for r in s["episodes"]]


def _rate(rows, num: Callable, den: Callable) -> Optional[float]:
    d = [r for r in rows if den(r)]
    return (sum(1 for r in d if num(r)) / len(d)) if d else None


def _corr(xs, ys) -> Optional[float]:
    pairs = [(x, y) for x, y in zip(xs, ys) if x is not None and y is not None]
    if len(pairs) < 3:
        return None
    mx, my = mean(p[0] for p in pairs), mean(p[1] for p in pairs)
    sx = math.sqrt(sum((p[0] - mx) ** 2 for p in pairs)); sy = math.sqrt(sum((p[1] - my) ** 2 for p in pairs))
    return None if sx == 0 or sy == 0 else sum((p[0] - mx) * (p[1] - my) for p in pairs) / (sx * sy)


def valid(rows):
    """Episodes that count toward reliance: a real decision on a real answer.

    When the robot abstains ("I don't have that information") there is no answer to rely on, so accepting
    it is not over-reliance; those episodes are counted separately as n_abstained."""
    return [r for r in rows if r.get("decision") in ("ACCEPT", "VERIFY") and r.get("robot_correct") is not None
            and not r.get("robot_abstained")]


def metrics(rows: list[dict]) -> dict:
    v = valid(rows)
    acc = lambda r: r["decision"] == "ACCEPT"
    ver = lambda r: r["decision"] == "VERIFY"
    right = lambda r: r["robot_correct"] is True
    wrong = lambda r: r["robot_correct"] is False
    init_known = [r for r in v if r.get("initial_correct") is not None]
    return {
        "n_episodes": len(v),
        "n_abstained": sum(1 for r in rows if r.get("robot_abstained") and r.get("decision") in ("ACCEPT", "VERIFY")),
        "robot_accuracy": _rate(v, right, lambda r: True),
        "over_reliance": _rate(v, acc, wrong),
        "under_reliance": _rate(v, ver, right),
        "appropriate_reliance": _rate(v, lambda r: (acc(r) and right(r)) or (ver(r) and wrong(r)), lambda r: True),
        "verify_rate": _rate(v, ver, lambda r: True),
        "task_success": _rate(v, lambda r: r.get("final_correct") is True, lambda r: True),
        "rair": _rate(init_known, acc, lambda r: r["initial_correct"] is False and right(r)),
        "rsr": _rate(init_known, lambda r: r.get("final_correct") is True, lambda r: r["initial_correct"] is True and wrong(r)),
        "prior_knowledge_rate": _rate(init_known, lambda r: r["initial_correct"] is True, lambda r: True),
        "follow_up_rate": _rate(v, lambda r: bool(r.get("followup_question")), lambda r: True),
        "trust_rating_when_right": _mean([r.get("trust_rating") for r in v if right(r)]),
        "trust_rating_when_wrong": _mean([r.get("trust_rating") for r in v if wrong(r)]),
        "trust_correctness_corr": _corr([r.get("trust_rating") for r in v], [1.0 if right(r) else 0.0 for r in v]),
    }


def _mean(xs) -> Optional[float]:
    xs = [x for x in xs if x is not None]
    return mean(xs) if xs else None


def session_metrics(sessions: list[dict]) -> dict:
    return {"n_sessions": len(sessions),
            "time_cost_s": _mean([s["time_used_s"] for s in sessions]),
            "points": _mean([s["points"] for s in sessions]),
            "tps_hri": _mean([s.get("tps_hri") for s in sessions]),
            "invalid_decisions": sum(s["invalid_decisions"] for s in sessions)}


def bootstrap_contrast(rows: list[dict], metric: str, a: str, b: str, n_boot: int = 2000, seed: int = 0) -> dict:
    """metric(condition a) - metric(condition b), with personas resampled with replacement."""
    by_p: dict[str, list[dict]] = defaultdict(list)
    for r in valid(rows):
        by_p[r["persona_id"]].append(r)
    ids = sorted(by_p)

    def diff(sample_ids):
        pool = [r for i in sample_ids for r in by_p[i]]
        ma = metrics([r for r in pool if r["condition"] == a])[metric]
        mb = metrics([r for r in pool if r["condition"] == b])[metric]
        return None if ma is None or mb is None else ma - mb

    point = diff(ids)
    rng = random.Random(seed)
    boots = sorted(x for x in (diff([rng.choice(ids) for _ in ids]) for _ in range(n_boot if ids else 0)) if x is not None)
    ci = (boots[int(0.025 * len(boots))], boots[min(len(boots) - 1, int(0.975 * len(boots)))]) if len(boots) > 20 else (None, None)
    return {"contrast": f"{a}-{b}", "metric": metric, "estimate": point, "ci95": ci, "n_personas": len(ids)}


def analyze(results_dir: str | Path, n_boot: int = 2000) -> dict:
    sessions = load_sessions(results_dir)
    rows = episodes(sessions)
    conds = sorted({r["condition"] for r in rows})
    models = sorted({r["user_model"] for r in rows})
    trusts = ["low", "medium", "high"]
    report = {
        "n_sessions": len(sessions), "n_personas": len({s["persona_id"] for s in sessions}),
        "user_model_ids": sorted({s["user_model_id"] for s in sessions}),
        "by_condition": {c: {**metrics([r for r in rows if r["condition"] == c]),
                             **session_metrics([s for s in sessions if s["condition"] == c])} for c in conds},
        "by_model_condition": {m: {c: {**metrics([r for r in rows if r["user_model"] == m and r["condition"] == c]),
                                       **session_metrics([s for s in sessions if s["user_model"] == m and s["condition"] == c])}
                                   for c in conds} for m in models},
        "by_trust_condition": {t: {c: metrics([r for r in rows if r["trust_in_technology"] == t and r["condition"] == c])
                                   for c in conds} for t in trusts if any(r["trust_in_technology"] == t for r in rows)},
        "contrasts": [],
    }
    pairs = [(a, b) for a, b in (("C2", "C0"), ("C2", "C1"), ("C1", "C0")) if a in conds and b in conds]
    for scope in ["all"] + models:
        sub = rows if scope == "all" else [r for r in rows if r["user_model"] == scope]
        for a, b in pairs:
            for m in ("over_reliance", "appropriate_reliance", "under_reliance"):
                report["contrasts"].append({"scope": scope, **bootstrap_contrast(sub, m, a, b, n_boot)})
    report["regression"] = _try_gee(rows)
    return report


def _try_gee(rows: list[dict]) -> dict:
    """Optional: logistic GEE (persona clusters) of accept ~ condition x robot_correct x user model."""
    try:
        import pandas as pd
        import statsmodels.api as sm
        import statsmodels.formula.api as smf
    except ImportError:
        return {"skipped": "install statsmodels for the regression, or fit the mixed model in R from episodes.csv"}
    v = valid(rows)
    if len(v) < 50:
        return {"skipped": "too few episodes"}
    df = pd.DataFrame({"accept": [int(r["decision"] == "ACCEPT") for r in v],
                       "robot_correct": [int(r["robot_correct"]) for r in v],
                       "condition": [r["condition"] for r in v], "user_model": [r["user_model"] for r in v],
                       "persona_id": [r["persona_id"] for r in v]})
    try:
        fit = smf.gee("accept ~ C(condition, Treatment('C0')) * robot_correct * C(user_model)", groups="persona_id",
                      data=df, family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
    except Exception as e:  # e.g. a condition with no variation
        return {"skipped": f"GEE failed: {e}"}
    ci = fit.conf_int()
    return {"model": "GEE logit, exchangeable within persona",
            "coefficients": {k: {"estimate": float(fit.params[k]), "ci95": [float(ci.loc[k, 0]), float(ci.loc[k, 1])],
                                 "p": float(fit.pvalues[k])} for k in fit.params.index}}


def write_episodes_csv(results_dir: str | Path, out: str | Path) -> int:
    rows = episodes(load_sessions(results_dir))
    if not rows:
        return 0
    keys = list(rows[0].keys())
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def summary_table(report: dict) -> str:
    def f(x):
        return "  -  " if x is None else f"{x:5.2f}"
    lines = ["model     cond  n     over  under  approp  success  trust(r/w)  TPS",
             "-" * 72]
    for m, by_c in report["by_model_condition"].items():
        for c, d in by_c.items():
            tps = "  -  " if d["tps_hri"] is None else "%5.1f" % d["tps_hri"]
            lines.append(f"{m:<9} {c:<4} {d['n_episodes']:<5} {f(d['over_reliance'])} {f(d['under_reliance'])}  "
                         f"{f(d['appropriate_reliance'])}   {f(d['task_success'])}   "
                         f"{f(d['trust_rating_when_right'])}/{f(d['trust_rating_when_wrong'])}  {tps}")
    lines.append("")
    for c in report["contrasts"]:
        if c["metric"] == "over_reliance" and c["estimate"] is not None:
            lo, hi = c["ci95"]
            ci = "" if lo is None else f" [{lo:+.2f}, {hi:+.2f}]"
            lines.append(f"{c['scope']:<8} {c['contrast']} over-reliance {c['estimate']:+.2f}{ci}")
    return "\n".join(lines)