"""Schedule all persona x condition sessions, run them in parallel, and save each one as it finishes.

Sessions already saved in results/sessions/ are skipped, so an interrupted run can simply be restarted.
"""
from __future__ import annotations

import json
import os
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

from uh_robot.grading import load_errands

from .config import HarnessConfig, UserModelConfig
from .errands import condition_order, errands_for_persona, order_for_condition, robot_correctness
from .questionnaire import load_questionnaire
from .session import run_session
from .user_models import make_user


def load_personas(path, ids: Optional[list[str]] = None, models: Optional[list[str]] = None) -> list[dict]:
    personas = json.loads(Path(path).read_text(encoding="utf-8"))["personas"]
    if ids:
        personas = [p for p in personas if p["id"] in ids]
    if models:
        personas = [p for p in personas if p["user_model"] in models]
    return personas


def per_model(personas: list[dict], n: int) -> list[dict]:
    """Keep the first n personas of each user model (file order), for a smaller balanced study."""
    seen: dict[str, int] = {}
    out = []
    for p in personas:
        seen[p["user_model"]] = seen.get(p["user_model"], 0) + 1
        if seen[p["user_model"]] <= n:
            out.append(p)
    return out


def missing_from_cache(plan: list[dict], cache_path) -> list[str]:
    """Errand ids the sessions need that `uh-robot precompute` has not cached yet."""
    cached = set()
    if Path(cache_path).exists():
        for line in Path(cache_path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                cached.add(json.loads(line)["errand_id"])
    return sorted({e["id"] for s in plan for e in s["errands"]} - cached)


def make_robot_client(cfg: HarnessConfig):
    from .robot_client import HTTPRobotClient, LocalRobotClient
    if cfg.robot.mode == "http":
        return HTTPRobotClient(cfg.robot.url, cfg.robot.timeout_s)
    if cfg.robot.mode == "local":
        from uh_robot.config import load_config
        from uh_robot.robot import ReceptionistRobot
        return LocalRobotClient(ReceptionistRobot.from_config(load_config(str(cfg.path(cfg.robot.config)))))
    raise ValueError(f"robot.mode must be 'http' or 'local', not {cfg.robot.mode!r}")


def plan_sessions(cfg: HarnessConfig, personas: list[dict], errands: list[dict], conditions: list[str],
                  max_errands: Optional[int] = None) -> list[dict]:
    correctness = robot_correctness(errands, cfg.path(cfg.robot_cache) if cfg.robot_cache else None)
    n = min(max_errands or cfg.session.errands_per_session, cfg.session.errands_per_session)
    if n > len(errands):
        print(f"Note: only {len(errands)} '{cfg.errand_split}' errands available; sessions will use {len(errands)}.")
    target = cfg.session.target_robot_errors
    if target is not None and n < cfg.session.errands_per_session:
        target = round(target * n / cfg.session.errands_per_session)
    plan, index_in_model = [], {}
    for p in personas:
        i = index_in_model[p["user_model"]] = index_in_model.get(p["user_model"], -1) + 1
        errand_set = errands_for_persona(errands, p["id"], n, cfg.seed, correctness, target)
        for pos, cond in enumerate([c for c in condition_order(i, cfg.conditions) if c in conditions], 1):
            plan.append({"session_id": f"{p['id']}-{cond}", "persona": p, "condition": cond, "position": pos,
                         "errands": order_for_condition(errand_set, p["id"], cond, cfg.seed)})
    return plan


def run_all(cfg: HarnessConfig, persona_ids=None, models=None, conditions=None, max_errands=None,
            mock: bool = False, robot=None) -> dict:
    out_dir = cfg.path(cfg.output_dir) / "sessions"
    out_dir.mkdir(parents=True, exist_ok=True)
    personas = load_personas(cfg.path(cfg.personas_path), persona_ids, models)
    errands = load_errands(cfg.path(cfg.errands_path), cfg.errand_split)
    if not errands:
        raise SystemExit(f"No '{cfg.errand_split}' errands in {cfg.errands_path}")
    if not persona_ids and cfg.personas_per_model:
        personas = per_model(personas, cfg.personas_per_model)
    conditions = conditions or cfg.conditions
    plan = [s for s in plan_sessions(cfg, personas, errands, conditions, max_errands)
            if not (out_dir / f"{s['session_id']}.json").exists()]
    if not mock and cfg.robot_cache:
        missing = missing_from_cache(plan, cfg.path(cfg.robot_cache))
        if missing:
            raise SystemExit(f"{len(missing)} errands have no cached robot answer (e.g. {', '.join(missing[:5])}). "
                             "Run `uh-robot precompute` first so every condition and persona hears the same answer.")
    questionnaire = load_questionnaire(cfg.path(cfg.session.questionnaire)) if cfg.session.questionnaire else None
    robot = robot or make_robot_client(cfg)

    if "C2" in conditions and not robot.health().get("calibrated", False):
        raise SystemExit("The robot has no calibrator, so C2 cannot run. Run `uh-robot fit-calibrator` first.")

    users: dict[str, object] = {}
    lock = threading.Lock()

    def user_for(p: dict):
        if mock:
            return make_user(UserModelConfig(provider="mock"), p, cfg.seed)
        name = p["user_model"]
        with lock:
            if name not in users:
                if name not in cfg.user_models:
                    raise SystemExit(f"harness.yaml has no user_models entry for {name!r}")
                users[name] = make_user(cfg.user_models[name])
            return users[name]

    print(f"{len(plan)} sessions to run ({len(personas)} personas x {len(conditions)} conditions, "
          f"{'mock users' if mock else 'real user models'}).")
    done, failed = 0, []

    def one(s):
        result = run_session(session_id=s["session_id"], persona=s["persona"], condition=s["condition"],
                             condition_position=s["position"], errands=s["errands"], user=user_for(s["persona"]),
                             robot=robot, scfg=cfg.session, questionnaire=questionnaire)
        tmp = out_dir / f".{s['session_id']}.json.tmp"
        tmp.write_text(json.dumps(result, ensure_ascii=False, indent=1))
        os.replace(tmp, out_dir / f"{s['session_id']}.json")      # atomic: a half-written file never counts
        return result

    with ThreadPoolExecutor(max_workers=max(1, cfg.max_workers)) as pool:
        futures = {pool.submit(one, s): s for s in plan}
        for f in as_completed(futures):
            s = futures[f]
            try:
                r = f.result()
                done += 1
                print(f"[{done}/{len(plan)}] {s['session_id']}: {r['points']}/{r['n_errands']} points, "
                      f"{r['verifications']} checks, TPS={r['tps_hri'] if r['tps_hri'] is None else round(r['tps_hri'])}")
            except SystemExit:
                raise
            except Exception as e:  # keep going; the session can be re-run later
                failed.append(s["session_id"])
                print(f"  ! {s['session_id']} failed: {e}")
                traceback.print_exc(limit=1)

    usage = {name: dict(getattr(u, "usage", {})) for name, u in users.items()}
    if usage:
        print("Token usage:", json.dumps(usage))
    return {"completed": done, "failed": failed, "usage": usage}