"""night_supervisor.py for the knob benchmark, with its own status file (knob-status.json by default), so its events
never mix into round 4's night-status.json. Everything else is night_supervisor's: policy-server health checks and
restarts, resume-on-crash, the report after each stage, the deadline, the stay-awake request."""
import argparse

import night_supervisor as ns

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--plan", required=True)
    p.add_argument("--deadline", required=True, help="local ISO time, e.g. 2026-10-25T12:00")
    p.add_argument("--port", type=int, default=8780)
    p.add_argument("--status", default="knob-status.json")
    p.add_argument("--keep-server", action="store_true")
    a = p.parse_args()
    ns.STATUS = ns.ROOT / a.status  # status() reads the module global at call time
    ns.main(a)
