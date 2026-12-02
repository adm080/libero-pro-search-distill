"""Branching search: re-sample only what comes after a promising moment, instead of whole episodes.

The knob trials (knob_bench.py) re-run every try from the start: the approach that was often fine is simulated
again, and the policy is queried again for it. Here each simulator runs rollouts asynchronously:
  - a rollout starts either fresh (from the scene's start; probability --p-fresh) or from a saved moment (a node) of
    an earlier failed rollout, restored exactly with branch_sim (bit-identical to never having stopped);
  - every rollout draws fresh N(0, I) noise for its queries, scaled by --temperature (1 = plain pi0.5);
  - while it runs it saves a node every --stride replans (not in the last 4), with the trajectory so far;
  - when it ends, its nodes join the pool with its final progress score (long_dycors.progress_score on the whole
    trajectory from the scene's start); the pool keeps the --keep best failed rollouts.
Choosing a node: a rollout with weight exp((score - best) / --tau) / (1 + times already branched), then one of its
nodes uniformly (shallow and deep branch points alike). A node that produced a success counts 3 extra branchings, so
the search moves on instead of re-finding the same success.
Asynchronous slots: a simulator whose rollout ends starts the next at once, instead of waiting for the slowest
episode of a lockstep round. --p-fresh 1 (no branching) isolates that gain: plain resampling, asynchronous.

Budget: --budget-steps simulated control steps (default 1,000 episodes x the suite's step limit, the most a
1,000-evaluation knob trial can use). Successes store the whole action sequence from the scene's start: since a
restore is exact, replaying it from the start without any restore reproduces the episode (test_branch_search.py).
Rows (episodes.jsonl) carry the fields knob_report.py scores, plus elapsed seconds (wall-clock for per-hour yields).
"""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

from branch_sim import BranchPool
from ejection_filter import ejection_check
from knob_bench import PATH_STRIDE, infer_with_retry, worker_failure
from long_dycors import progress_score
from scene_dycors import FRESH_BASE, base_noise
from steer_episodes import PolicyClient, outcome_score
from steer_sim import activate, max_steps

ROOT = Path(__file__).resolve().parent


def rollout_noise(seed, scene_key, rid, query, scale):
    """Fresh N(0, I) per (rollout, query); rollout 0 uses the scene's base noise (plain pi0.5's first episode)."""
    if rid == 0:
        eps = base_noise(seed, *scene_key, query)
    else:
        h = int(hashlib.sha256(f"branch/{seed}/{scene_key}/{rid}".encode()).hexdigest()[:8], 16)
        eps = np.random.default_rng([h, query]).standard_normal((50, 32)).astype(np.float32)
    return eps if scale == 1.0 else (eps * np.float32(scale)).astype(np.float32)


class NodePool:
    """Saved moments of the best failed rollouts."""

    def __init__(self, keep, tau, rng):
        self.keep, self.tau, self.rng = keep, tau, rng
        self.rollouts = {}  # rid -> {"score", "nodes", "branched"}

    def add(self, rid, score, nodes):
        if nodes:
            self.rollouts[rid] = {"score": score, "nodes": nodes, "branched": 0}
        if len(self.rollouts) > self.keep:
            worst = min(self.rollouts, key=lambda r: self.rollouts[r]["score"])
            del self.rollouts[worst]

    def choose(self):
        if not self.rollouts:
            return None
        rids = list(self.rollouts)
        best = max(self.rollouts[r]["score"] for r in rids)
        w = np.array([math.exp((self.rollouts[r]["score"] - best) / self.tau) / (1 + self.rollouts[r]["branched"])
                      for r in rids])
        rid = rids[int(self.rng.choice(len(rids), p=w / w.sum()))]
        entry = self.rollouts[rid]
        entry["branched"] += 1
        return rid, entry["nodes"][int(self.rng.integers(len(entry["nodes"])))]

    def penalize(self, rid, amount=3):
        if rid in self.rollouts:
            self.rollouts[rid]["branched"] += amount


class Rollout:
    def __init__(self, rid, parent, node, scale):
        self.rid, self.parent, self.scale = rid, parent, scale
        self.query = node["query"] if node else 0
        self.start_query = self.query
        prefix = node["prefix"] if node else None
        self.rec = {k: list(prefix[k]) for k in ("state", "action", "body_pos", "eef")} if prefix else None
        self.own_steps, self.success, self.nodes = 0, False, []

    @property
    def steps(self):
        return len(self.rec["action"])


def finalize(r, goal, body_names):
    rec = {**r.rec, "body_names": body_names}
    eef = np.asarray(r.rec["eef"], dtype=np.float64)
    closes = [t for t, a in enumerate(r.rec["action"]) if a[-1] > 0]
    distances = [g["xy_distance"] for g in goal if g["xy_distance"] is not None and not g["satisfied"]]
    row = {"rollout": r.rid, "parent": r.parent, "start_query": r.start_query, "scale": r.scale,
           "success": bool(r.success), "steps": r.steps, "own_steps": r.own_steps,
           "goal_fraction": float(np.mean([g["satisfied"] for g in goal])) if goal else float(r.success),
           "min_unsatisfied_xy_distance": float(min(distances)) if distances else 0.0, "goal": goal,
           "eef_path": np.round(eef[::PATH_STRIDE], 4).tolist(),
           "first_close": None if not closes else {"step": closes[0], "eef": np.round(eef[closes[0]], 4).tolist()},
           "final_bodies": np.round(np.asarray(r.rec["body_pos"][-1], dtype=np.float64), 4).tolist()}
    verdict, hits = ejection_check(r.rec["body_pos"], r.rec["eef"], body_names)
    if verdict != "clean":
        row["physics_check"] = {"verdict": verdict, "hits": hits}
    if row["success"] and verdict == "ejection":
        row.update(success=False, ejected=True)
    row["score"] = 0.0 if row.get("ejected") else progress_score(goal, rec, row["success"])
    row["outcome_score"] = outcome_score(row)
    return row, rec


def save_rollout(out, row, rec, folder_name="successes"):
    folder = out / folder_name
    folder.mkdir(exist_ok=True)
    np.savez_compressed(folder / f"rollout{row['rollout']:05d}.npz", action=np.asarray(rec["action"], dtype=np.float32),
                        state=np.asarray(rec["state"], dtype=np.float32), body_pos=np.asarray(rec["body_pos"], dtype=np.float32),
                        eef=np.asarray(rec["eef"], dtype=np.float32), body_names=np.asarray(rec["body_names"]))


def main(a):
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    suite, task, scene = a.scene.split(":")
    task, scene = int(task), int(scene)
    assert scene >= FRESH_BASE, f"{a.scene}: official benchmark scene; use a fresh layout"
    limit = max_steps(suite)
    budget = a.budget_steps or 1000 * limit
    protocol = {"scene": a.scene, "method": "branch", "dirs": 0, "temperature": a.temperature, "p_fresh": a.p_fresh,
                "stride": a.stride, "keep": a.keep, "tau": a.tau, "budget_steps": budget, "workers": a.workers,
                "replan": a.replan, "seed": a.seed, "objective": "progress"}
    if (out / "protocol.json").exists():
        assert json.loads((out / "protocol.json").read_text()) == json.loads(json.dumps(protocol)), \
            "Protocol changed; use a new output directory"
    else:
        (out / "protocol.json").write_text(json.dumps(protocol, indent=2))
    log = out / "episodes.jsonl"
    assert not log.exists() or (out / "completion.json").exists() is False, "finished run"
    if log.exists():  # rollouts restart from scratch on resume (the node pool lives in memory): keep the log apart
        log.rename(out / f"episodes-interrupted-{int(time.time())}.jsonl")
    activate("libero_pro")
    client = PolicyClient(a.port)
    (out / "policy.json").write_text(json.dumps({k: client.metadata.get(k) for k in ("checkpoint", "expert_weights")}))
    rng = np.random.default_rng(a.seed)
    nodes = NodePool(a.keep, a.tau, rng)
    job = {"suite": suite, "task_id": task, "episode": scene, "attempt": 0,
           "scene_file": str((ROOT / f"scenes/{suite}-{task}-fresh.npz").resolve()), "scene_index": scene - FRESH_BASE}
    pool = BranchPool(a.workers, "libero_pro")
    started = time.perf_counter()
    try:
        prepared = pool.call("prepare", {w: (job, a.seed) for w in range(a.workers)})
        body_names = prepared[0]["bodies"]["names"]
        start_snap = pool.call("snapshot", {0: None})[0]
        start_node = {"query": 0, "snap": start_snap, "prefix": None}
        obs, slots = {}, {}
        used, next_rid, finished, successes = 0, 0, 0, 0

        def launch(w):
            nonlocal next_rid
            pick = None if (next_rid == 0 or rng.random() < a.p_fresh) else nodes.choose()
            parent, node = (None, start_node) if pick is None else pick
            res = pool.call("restore", {w: node["snap"]})[w]
            r = Rollout(next_rid, parent, None if pick is None else node, a.temperature)
            if r.rec is None:
                r.rec = {"state": [], "action": [], "body_pos": [res["bodies"]["pos"]], "eef": [res["bodies"]["eef"]]}
            next_rid += 1
            obs[w], slots[w] = res["observation"], r

        def recover(exc):
            # a simulator worker died (seen on PC2 during env work): rebuild the pool; the node pool's snapshots live
            # in this process, so branching resumes from them; the rollouts in flight are dropped (their steps stay
            # counted)
            nonlocal pool
            print(json.dumps({"worker_crash": repr(exc)}), flush=True)
            pool.close()
            pool = BranchPool(a.workers, "libero_pro")
            pool.call("prepare", {w: (job, a.seed) for w in range(a.workers)})
            slots.clear()
            obs.clear()
            for w in range(a.workers):
                if used < budget:
                    launch(w)

        def replan_all():
            """One policy query for every running rollout, its 5 actions, then finish and relaunch ended rollouts."""
            nonlocal used, finished, successes
            active = sorted(slots)
            idx = [w if w in slots else active[0] for w in range(a.workers)]
            for w in active:  # save a node at this replan (before its chunk) unless near the end
                r = slots[w]
                if r.query > r.start_query and r.query % a.stride == 0 and r.steps + 4 * a.replan < limit:
                    snap = pool.call("snapshot", {w: None})[w]
                    r.nodes.append({"query": r.query, "snap": snap,
                                    "prefix": {k: list(r.rec[k]) for k in ("state", "action", "body_pos", "eef")}})
            batch = {k: np.stack([obs[w][k] for w in idx]) for k in ["image", "wrist_image", "state"]}
            noise = np.stack([rollout_noise(a.seed, (suite, task, scene), slots[w].rid, slots[w].query, a.temperature)
                              for w in idx])
            pred = infer_with_retry(client, batch, [prepared[0]["instruction"]] * a.workers, [0] * a.workers, noise)
            for tick in range(a.replan):
                moving = [w for w in active if not slots[w].success and slots[w].steps < limit]
                if not moving:
                    break
                for w in moving:
                    slots[w].rec["state"].append(obs[w]["state"])
                    slots[w].rec["action"].append(pred["actions"][w][tick])
                results = pool.call("step", {w: pred["actions"][w][tick] for w in moving})
                for w, res in results.items():
                    obs[w] = res["observation"]
                    slots[w].success = res["success"]
                    slots[w].rec["body_pos"].append(res["bodies"]["pos"])
                    slots[w].rec["eef"].append(res["bodies"]["eef"])
                    slots[w].own_steps += 1
                    used += 1
            for w in active:
                slots[w].query += 1
            for w in [w for w in active if slots[w].success or slots[w].steps >= limit]:
                goal = pool.call("progress", {w: None})[w]["goal"]
                r = slots.pop(w)
                row, rec = finalize(r, goal, body_names)
                row["elapsed"] = round(time.perf_counter() - started, 1)
                finished += 1
                if row["success"]:
                    successes += 1
                    save_rollout(out, row, rec)
                    if r.parent is not None:
                        nodes.penalize(r.parent)
                else:
                    nodes.add(r.rid, row["score"], r.nodes)
                if a.save_all:
                    save_rollout(out, row, rec, "rollouts")
                with log.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({**row, "attempt": finished - 1, "round": finished - 1, "restart": 0,
                                        "u": [], "round_seconds": 0.0}) + "\n")
                if used < budget:
                    launch(w)

        for w in range(a.workers):
            launch(w)
        crashes = 0
        while slots:
            try:
                replan_all()
            except Exception as exc:
                crashes += 1
                if not worker_failure(exc) or crashes > 10:
                    raise
                recover(exc)
            status = {"rollouts": finished, "successes": successes, "steps_used": used, "budget_steps": budget,
                      "pool": len(nodes.rollouts), "worker_crashes": crashes,
                      "seconds": round(time.perf_counter() - started, 1)}
            (out / "status.json").write_text(json.dumps(status, indent=2))
    finally:
        pool.close()
    (out / "completion.json").write_text(json.dumps({"rollouts": finished, "successes": successes, "steps": used}))
    print(json.dumps(status), flush=True)
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scene", required=True, help="suite:task:scene, a fresh layout")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--p-fresh", type=float, default=0.25, help="chance a rollout starts from the scene's start")
    p.add_argument("--stride", type=int, default=2, help="replans between saved nodes")
    p.add_argument("--keep", type=int, default=16, help="failed rollouts kept in the node pool")
    p.add_argument("--tau", type=float, default=0.1, help="softness of the choice among kept rollouts (score units)")
    p.add_argument("--budget-steps", type=int, default=0, help="simulated control steps (0 = 1,000 x the step limit)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--replan", type=int, default=5)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--save-all", action="store_true", help="also store every rollout's actions and tracks (rollouts/)")
    p.add_argument("--port", type=int, default=8780)
    p.add_argument("--output", required=True)
    main(p.parse_args())
