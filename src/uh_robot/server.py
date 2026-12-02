"""REST API so the persona harness (or a robot front end) can talk to the receptionist robot.

POST /ask    {"question": str, "condition": "C0"|"C1"|"C2", "session_id"?: str, "errand_id"?: str}
POST /reset  {"session_id": str}
GET  /health
"""
from __future__ import annotations

import asyncio

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from .express import CONDITIONS
from .robot import ReceptionistRobot


def create_app(robot: ReceptionistRobot) -> Starlette:
    lock = asyncio.Lock()   # one generation at a time: local LLM servers are usually single-GPU

    async def ask(request: Request):
        try:
            body = await request.json()
        except ValueError:
            return JSONResponse({"error": "body must be JSON"}, status_code=400)
        question = str(body.get("question", "")).strip()
        condition = body.get("condition", "C2")
        if not question:
            return JSONResponse({"error": "question is required"}, status_code=400)
        if condition not in CONDITIONS:
            return JSONResponse({"error": f"condition must be one of {list(CONDITIONS)}"}, status_code=400)
        async with lock:
            try:
                reply = await asyncio.to_thread(robot.respond, question, condition,
                                                body.get("session_id"), body.get("errand_id"))
            except (RuntimeError, ValueError) as e:
                return JSONResponse({"error": str(e)}, status_code=503)
        return JSONResponse(reply.to_dict())

    async def reset(request: Request):
        body = await request.json()
        robot.reset_session(str(body.get("session_id", "")))
        return JSONResponse({"ok": True})

    async def health(request: Request):
        return JSONResponse({"ok": True, "calibrated": robot.calibrator is not None,
                             "cached_errands": len(robot.cache) if robot.cache is not None else 0})

    return Starlette(routes=[Route("/ask", ask, methods=["POST"]), Route("/reset", reset, methods=["POST"]),
                             Route("/health", health, methods=["GET"])])
