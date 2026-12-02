"""Proposed ejection filter for search successes (NOT wired into any running script; see filter-proposal.patch).

A MuJoCo "ejection" is a physics glitch, not a manipulation skill: an object squeezed between a gripper
finger and something rigid builds up penetration and is popped out far faster than anything the robot
moves (Goal 5 layout 1003: plate 2.0-3.2 m/s sideways while the gripper moved 0.14-0.30 m/s).
The check needs only the world positions of every body in env.obj_body_id and of the end effector at
each 20 Hz control step (positions after the 10 settle steps of Slot.prepare, then after every step).

Thresholds come from replaying all 1,405 saved successes (runs/ejection-audit/report.md):
  gripper top speed 0.30 m/s; a carried object moves with it; a released object falls (up to 1.5 m/s,
  straight down) and may topple or slip sideways at up to ~0.8 m/s. Max horizontal speed per success:
  p99 0.55 m/s. Every success-making ejection found had a body > 2 m/s sideways.
Verdicts:
  "ejection"  some body moved > 1.0 m/s horizontally or > 1.0 m/s upward during the episode   -> reject
  "warn"      some body moved > 0.6 m/s horizontally and > 3x the gripper's speed (grasp slips,
              knocked distractors, topples; real physics in 8 of 8 audited cases)            -> keep, log
  "layout"    a body was already flung during the settle steps (off the table or > 1 m/s at step 0):
              the fresh layout's initial state is broken; not the policy's doing             -> keep, log
  "clean"
Vertical falls are always exempt.
"""
import numpy as np

HORIZ_LIMIT = 1.0     # m/s
UP_LIMIT = 1.0        # m/s
WARN_HORIZ = 0.6      # m/s ...
WARN_RATIO = 3.0      # ... and this many times the end-effector speed


def ejection_check(pos, eef, names, dt=0.05):
    """pos: (T+1, N, 3) body positions per control step; eef: (T+1, 3); names: N body names.
    Returns (verdict, hits) with hits = [{body, step, horiz_m_s, up_m_s, eef_m_s, rule}, ...] (at most 10)."""
    pos, eef = np.asarray(pos, dtype=float), np.asarray(eef, dtype=float)
    if len(pos) < 2:
        return "clean", []
    v = np.diff(pos, axis=0) / dt
    horiz = np.linalg.norm(v[:, :, :2], axis=2)
    up = v[:, :, 2]
    ee = np.linalg.norm(np.diff(eef, axis=0), axis=1) / dt
    p0 = pos[0]
    # (tables differ in height between suites, e.g. Object scenes sit near z = 0, so only far-away or
    # already-flying bodies count)
    layout = (np.abs(p0[:, 0]) > 1.5) | (np.abs(p0[:, 1]) > 1.5) | (p0[:, 2] > 2.0) | (p0[:, 2] < -0.5) | \
             (horiz[0] > HORIZ_LIMIT) | (up[0] > UP_LIMIT)
    hits, verdicts = [], set()
    for j, name in enumerate(names):
        if layout[j]:
            hits.append({"body": str(name), "step": 0, "rule": "layout",
                         "start_xyz": [round(float(x), 2) for x in p0[j]]})
            verdicts.add("layout")
            continue
        strong = np.flatnonzero((horiz[:, j] > HORIZ_LIMIT) | (up[:, j] > UP_LIMIT))
        weak = np.flatnonzero((horiz[:, j] > WARN_HORIZ) & (horiz[:, j] > WARN_RATIO * ee))
        for rule, steps in (("ejection", strong), ("warn", weak if not len(strong) else [])):
            if len(steps):
                t = int(steps[0])
                hits.append({"body": str(name), "step": t, "rule": rule, "horiz_m_s": round(float(horiz[t, j]), 2),
                             "up_m_s": round(float(up[t, j]), 2), "eef_m_s": round(float(ee[t]), 2)})
                verdicts.add(rule)
    for verdict in ("ejection", "warn", "layout"):
        if verdict in verdicts:
            return verdict, hits[:10]
    return "clean", []
