"""Example client: how the persona harness talks to the robot's REST API (`uh-robot serve`).

    python examples/ask_robot.py "Where do I get my Cougar Card?" --condition C2 --errand E001
"""
import argparse

import requests

p = argparse.ArgumentParser()
p.add_argument("question")
p.add_argument("--condition", default="C2", choices=["C0", "C1", "C2"])
p.add_argument("--errand", default=None, help="errand id, so every condition reuses the same cached answer")
p.add_argument("--session", default=None, help="reuse a session id to ask a follow-up")
p.add_argument("--url", default="http://127.0.0.1:8000")
a = p.parse_args()

s = requests.Session()
s.trust_env = False   # talk to the local server directly, not through any HTTP proxy
r = s.post(f"{a.url}/ask", json={"question": a.question, "condition": a.condition,
                                  "errand_id": a.errand, "session_id": a.session}, timeout=300)
r.raise_for_status()
reply = r.json()
print(reply["text"])
print(f"(level={reply['level']}, raw={reply['raw_confidence']:.2f}, "
      f"calibrated={reply['calibrated_confidence']}, session={reply['session_id']})")
