"""Knob benchmark: how fast does a knob design turn simulator time into valuable successes?

The training system's job is to find success data on scenes the policy fails, as fast and cheaply as possible
(the user, 2026-10-24). What the search may change about pi0.5's behaviour (the knob) and how it chooses (the
optimizer) decide that speed. One trial = one scene x one arm x --budget evaluations (1,000 by default), never stopped
early, so every arm spends the same number of episodes and the yields compare. knob_report.py scores the logs:
distinct clean successes per hour and per 1,000 evaluations, evaluations to the first success, the best-progress
curve.

Arms:
  --method resample   fresh N(0, I) noise for every episode: plain pi0.5 re-drawn, the baseline a knob must beat
                      (evaluation 0 uses the scene's base noise, the same first episode as every knob arm)
  --method random     u uniform in the knob box (the old control)
  --method dycors     long_dycors.ScenePlan: symmetric Latin hypercube of 2(d+1) points (the first evaluation is
                      u = 0, plain pi0.5), DYCORS with the paper's settings for d dimensions, independent restarts
                      when sigma reaches its floor
Knobs:
  --dirs K            K noise directions mixed as in steer_episodes.noise_from_z, (eps + sum z_j E_j) / sqrt(1 + |z|^2)
                      with z = 3u: exactly N(0, I) for any fixed u. 8 is the production setting.
  --temperature knob  one more coordinate u_T scales the final noise by s = 1 + 0.5 u_T (0.5 to 1.5). s != 1 leaves
                      the training distribution on purpose: below 1 the policy samples closer to its typical action.
  --temperature 0.75  a fixed scale for every episode (with --method resample: does temperature alone change the
                      success rate?)
  --min-restart-evals N  DYCORS restarts (new basis, new design, empty surrogate) only after N evaluations in the
                      current restart (production restarts at the step-size floor, every ~70 on 1116); earlier floors
                      reset the step size and keep the data (LongRestartPlan)
  --phase-blocks B    B blocks of K knobs, and each replanning query uses the block of the phase the robot is in
                      (long_dycors.phase_of: 0 = first approach, 1 = first carry, 2 = next approach, ..., read from the
                      executed gripper commands), so the approach and the carry are steered separately instead of by
                      one shared code (the user's point, 2026-10-24). B = 1 is the shared code (production).
Objective: --objective novelty scores a success 1 only if its end-effector path is at least 2 cm RMS from every
earlier success of the trial, and a repeat 0.5 (a near miss): plain success-seeking re-finds one success many times
(1116 at temperature 0.7: 208 successes in 832 tries but 14 distinct), and repeats are not new training data.
--objective milestone scores goal milestones (reach / grasp / move toward / satisfy each goal object, joint
progress for fixtures) weighted by how rarely the trial has achieved them, and halves a try that carried an object
no goal names: the progress score ranked "easy half done, then the wrong item" (Long 6: ~0.48) above "the right item
taken" (~0.24). milestone-novelty adds the novelty rule. Scores move with the counts; the surrogate's data is
rescored every round (rescore), so a resume replays the same decisions.
Production settings otherwise: --objective progress (long_dycors.progress_score), a new basis per restart, the
ejection filter (an ejection "success" scores 0 and does not count), 8 simulators per round, replan 5. Images are not
stored: a success replays bit-exactly on the same PC from its u, seed and basis. Resumable from episodes.jsonl.
"""
import argparse
import hashlib
import http.client
import json
import math
import time
import urllib.error
from collections import Counter
from pathlib import Path

import numpy as np

from analyze_failures import carried
from ejection_filter import ejection_check
from long_dycors import BASIS_SEED, SHORT, SIGMA_INIT, ScenePlan, phase_of, progress_score
from scene_dycors import FRESH_BASE, base_noise
from steer_episodes import PolicyClient, noise_from_z, outcome_score
from steer_sim import SimulationPool, activate, max_steps

ROOT = Path(__file__).resolve().parent
TEMP_SPAN = 0.5  # temperature knob: s = 1 + TEMP_SPAN * u_T
PATH_STRIDE = 10  # control steps between stored end-effector samples (distinct-success clustering)
NOVELTY_M = 0.02  # --objective novelty: a success counts as new if its path is >= 2 cm RMS from every earlier one
DUPLICATE_SCORE = 0.5  # ... and a repeat scores like a near miss, so DYCORS moves on instead of re-finding it
MILESTONE_REACH = 0.04  # --objective milestone: the hand came within 4 cm of a goal object
DISTRACTOR_FACTOR = 0.5  # ... and a try that carried an object no goal predicate names scores half


def milestones(goal, rec):
    """Per-try events for --objective milestone. For each goal predicate: satisfied; for an open / close / turn-on
    predicate the joint fraction done; for an on / in predicate whose object is a body: reach (hand within 4 cm, or
    grasped),
    grasp (carried: off the table, moving with the closed gripper) and toward (closeness of its final position to
    the target, counted once grasped). Plus distractor: an object that no goal predicate names was carried."""
    pos, eef = np.asarray(rec["body_pos"], dtype=np.float64), np.asarray(rec["eef"], dtype=np.float64)
    closed = np.asarray(rec["action"])[:, -1] > 0 if len(rec["action"]) else np.zeros(0, dtype=bool)
    idx = {str(n): i for i, n in enumerate(rec["body_names"])}
    held = (lambda i: bool(carried(pos, eef, closed, i).any())) if len(closed) > 1 else (lambda i: False)
    events, named = {}, set()
    for k, g in enumerate(goal):
        p = [str(x) for x in g["predicate"]]
        named.update(p[1:])
        events[f"satisfied:{k}"] = float(g["satisfied"])
        if g.get("joint_remaining") is not None:
            events[f"joint:{k}"] = 1.0 - float(g["joint_remaining"])
        elif len(p) == 3 and p[1] in idx:
            i, d = idx[p[1]], g["xy_distance"]
            grasped = held(i)
            # a grasp counts as a reach: a mug is held at its rim or handle, beyond 4 cm of its body origin
            events[f"reach:{k}"] = float(grasped or np.linalg.norm(pos[:, i, :] - eef, axis=1).min() < MILESTONE_REACH)
            events[f"grasp:{k}"] = float(grasped)
            events[f"toward:{k}"] = (0.5 * math.exp(-d / 0.04) + 0.5 * math.exp(-d / 0.20)) if grasped and d is not None \
                else 0.0
    events["distractor"] = float(any(held(i) for n, i in idx.items() if n not in named))
    return events


def milestone_counts(rows):
    counts = Counter()
    for r in rows:
        for k, v in r.get("milestones", {}).items():
            counts[k] += min(1.0, float(v))
    return counts, len(rows)


def milestone_score(events, counts, n):
    """--objective milestone (the user, 2026-10-24: a try that takes the right item has more signal than one that
    finishes the easy half and then takes the wrong item, but the progress score ranked it lower). Each event weighs
    its surprisal in the trial so far, log((n + 2) / (n_e + 1)), so progress the policy rarely makes counts most and
    a step stops paying once the search has learned it; a try that carried a wrong item scores half. Success is
    scored 1 by the caller."""
    keys = [k for k in events if k != "distractor"]
    w = {k: math.log((n + 2) / (counts.get(k, 0.0) + 1)) for k in keys}
    total = sum(w.values())
    s = 0.95 * sum(w[k] * min(1.0, float(events[k])) for k in keys) / total if total > 0 else 0.0
    return s * (DISTRACTOR_FACTOR if events.get("distractor") else 1.0)


def row_score(r, counts, n, novelty):
    if r.get("ejected"):
        return 0.0
    if r["success"]:
        return DUPLICATE_SCORE if novelty and not r.get("novel") else 1.0
    return milestone_score(r["milestones"], counts, n)


def rescore(plan, rows, novelty):
    """--objective milestone: rescore the current restart's evaluations with the counts of every evaluation so far,
    so the surrogate fits one consistent objective while the weights move."""
    if not hasattr(plan, "y"):
        return
    counts, n = milestone_counts(rows)
    current = [r for r in rows if r["restart"] == plan.restart]
    assert len(current) == len(plan.y), (len(current), len(plan.y))
    plan.y = [row_score(r, counts, n, novelty) for r in current]
    plan.best = max(plan.y) if plan.y else -np.inf


def worker_failure(exc):
    # a simulator worker died (EOFError during env resets on PC2) or raised from inside robosuite (PC2 also showed
    # 'tuple_iterator' object has no attribute 'fixtures_dict' in set_visualization, a corrupted object that the next
    # attempt did not hit): both are worth a fresh pool
    return isinstance(exc, (EOFError, BrokenPipeError, ConnectionResetError, TimeoutError)) or (
        isinstance(exc, RuntimeError) and str(exc).startswith("Simulator worker"))


def infer_with_retry(client, *args, tries=5, wait=10):
    """client.infer, retried when the policy server does not answer (PC1 on 2026-10-24, under memory pressure: twice
    no connection for ~20 s, URLError WinError 10060). Safe: the answer depends only on the request, which carries
    the noise."""
    for attempt in range(tries):
        try:
            return client.infer(*args)
        except urllib.error.HTTPError:
            raise  # the server answered with an error; asking again will not change it
        except (urllib.error.URLError, ConnectionError, TimeoutError, http.client.HTTPException) as exc:
            if attempt == tries - 1:
                raise
            print(json.dumps({"server_retry": repr(exc), "attempt": attempt + 1}), flush=True)
            time.sleep(wait)


def resample_path(path, n=20):
    p = np.asarray(path, dtype=np.float64)
    if len(p) == 1:
        return np.repeat(p, n, axis=0)
    t, s = np.linspace(0, 1, len(p)), np.linspace(0, 1, n)
    return np.stack([np.interp(s, t, p[:, k]) for k in range(3)], axis=1)


def is_novel(path, kept):
    q = resample_path(path)
    return all(np.sqrt(((q - k) ** 2).sum(1).mean()) >= NOVELTY_M for k in kept)


class ResamplePlan:
    """--method resample: no knobs, the same interface as long_dycors.ScenePlan."""

    def __init__(self, suite, task, scene, budget):
        self.suite, self.task, self.scene, self.budget = suite, task, scene, budget
        self.tag = f"{SHORT[suite]}-{task}-{scene}"
        self.evals = self.successes = self.restart = 0
        self.success_evals, self.best_overall = [], -np.inf

    @property
    def done(self):
        return self.evals >= self.budget

    def propose(self, k):
        return [(np.zeros(0), {"phase": "resample"}) for _ in range(max(min(k, self.budget - self.evals), 0))]

    def record(self, x, info, score, success, replay=False):
        self.evals += 1
        if success:
            self.successes += 1
            self.success_evals.append(self.evals - 1)
        self.best_overall = max(self.best_overall, score)

    def end_round(self):
        pass


class LongRestartPlan(ScenePlan):
    """ScenePlan whose restarts wait until the current one has spent min_evals evaluations (the user, 2026-10-24: a
    longer restart trigger, ~400-500 evaluations, so the surrogate learns one knob space well; production restarts
    every ~70). Before that, a step size at its floor bounces back to its initial value: the search keeps its data,
    its basis and its incumbent and widens its steps again instead of starting over."""

    def __init__(self, *args, min_evals, **kwargs):
        self.min_evals, self.bounces = min_evals, 0
        super().__init__(*args, **kwargs)

    def end_round(self):
        if self.restart_due and not self.done and self.evals - self.restart_starts[-1] < self.min_evals:
            self.restart_due = False
            self.sigma, self.succ, self.fail = SIGMA_INIT, 0, 0
            self.bounces += 1
        super().end_round()


def knob_values(u, dirs, temperature, blocks=1):
    """Decision u in [-1, 1]^d -> (z for noise_from_z, blocks x dirs values, noise scale s)."""
    u = np.clip(np.asarray(u, dtype=np.float64), -1, 1)
    n = dirs * blocks
    if temperature == "knob":
        return 3.0 * u[:n], 1.0 + TEMP_SPAN * float(u[n])
    return 3.0 * u[:n], float(temperature)


def resample_noise(seed, suite, task, scene, attempt, query):
    """Fresh N(0, I) noise per (evaluation, query); evaluation 0 is the scene's base noise (plain pi0.5)."""
    if attempt == 0:
        return base_noise(seed, suite, task, scene, query)
    h = int(hashlib.sha256(f"resample/{seed}/{suite}/{task}/{scene}/{attempt}".encode()).hexdigest()[:8], 16)
    return np.random.default_rng([h, query]).standard_normal((50, 32)).astype(np.float32)


def episode_noise(job, query, seed, phase=0):
    j = job["job"]
    if job["kind"] == "resample":
        eps = resample_noise(seed, j["suite"], j["task_id"], j["episode"], j["attempt"], query)
    else:
        blocks = job.get("blocks", 1)
        z = job["z"] if blocks == 1 else np.asarray(job["z"]).reshape(blocks, -1)[phase]  # long_dycors.knob_block
        eps = noise_from_z(z, query, base_noise(seed, j["suite"], j["task_id"], j["episode"], query), job["basis"])
    return eps if job["scale"] == 1.0 else (eps * np.float32(job["scale"])).astype(np.float32)


def run_round(pool, client, jobs, seed, replan, objective):
    """One episode per job, in lockstep on the simulators named by job['worker'] (long_dycors.run_round without the
    camera frames, with the noise from episode_noise)."""
    size = len(pool.connections)
    by_worker = {j["worker"]: j for j in jobs}
    prepared = pool.call("prepare", {w: (j["job"], seed) for w, j in by_worker.items()})
    obs = {w: prepared[w]["observation"] for w in prepared}
    prompt = {w: prepared[w]["instruction"] for w in prepared}
    limit = {w: max_steps(by_worker[w]["job"]["suite"]) for w in prepared}
    rec = {w: {"state": [], "action": [], "body_pos": [prepared[w]["bodies"]["pos"]], "eef": [prepared[w]["bodies"]["eef"]],
               "body_names": prepared[w]["bodies"]["names"]} for w in prepared}
    success = {w: False for w in prepared}
    step = {w: 0 for w in prepared}
    phases = {w: [] for w in prepared}
    query = 0
    while True:
        active = [w for w in prepared if not success[w] and step[w] < limit[w]]
        if not active:
            break
        idx = [w if w in active else active[0] for w in range(size)]  # constant batch size
        batch = {k: np.stack([obs[w][k] for w in idx]) for k in ["image", "wrist_image", "state"]}
        current = {w: phase_of(rec[w]["action"], by_worker[w].get("blocks", 1)) for w in active}
        for w in active:
            phases[w].append(current[w])
        noise = np.stack([episode_noise(by_worker[w], query, seed, current[w]) for w in idx])
        pred = infer_with_retry(client, batch, [prompt[w] for w in idx], [0] * size, noise)
        for tick in range(replan):
            moving = [w for w in active if not success[w] and step[w] < limit[w]]
            if not moving:
                break
            for w in moving:
                rec[w]["state"].append(obs[w]["state"])
                rec[w]["action"].append(pred["actions"][w][tick])
            results = pool.call("step", {w: pred["actions"][w][tick] for w in moving})
            for w, result in results.items():
                obs[w], success[w] = result["observation"], result["success"]
                rec[w]["body_pos"].append(result["bodies"]["pos"])
                rec[w]["eef"].append(result["bodies"]["eef"])
                step[w] += 1
        query += 1
    final = pool.call("progress", {w: None for w in prepared})
    out = {}
    for w in prepared:
        goal = final[w]["goal"]
        distances = [g["xy_distance"] for g in goal if g["xy_distance"] is not None and not g["satisfied"]]
        eef = np.asarray(rec[w]["eef"], dtype=np.float64)
        closes = [t for t, a in enumerate(rec[w]["action"]) if a[-1] > 0]
        r = {"success": bool(success[w]), "steps": len(rec[w]["action"]),
             "goal_fraction": float(np.mean([g["satisfied"] for g in goal])) if goal else float(success[w]),
             "min_unsatisfied_xy_distance": float(min(distances)) if distances else 0.0, "goal": goal,
             # trajectory summaries for knob_report's distinct-success clustering
             "eef_path": np.round(eef[::PATH_STRIDE], 4).tolist(),
             "first_close": None if not closes else {"step": closes[0], "eef": np.round(eef[closes[0]], 4).tolist()},
             "final_bodies": np.round(np.asarray(rec[w]["body_pos"][-1], dtype=np.float64), 4).tolist(),
             **({"phase_queries": [phases[w].count(k) for k in range(by_worker[w]["blocks"])]}
                if by_worker[w].get("blocks", 1) > 1 else {}),
             "milestones": milestones(goal, rec[w]),
             "initial_observation_sha256": prepared[w]["initial_observation_sha256"], "instruction": prompt[w]}
        verdict, hits = ejection_check(rec[w]["body_pos"], rec[w]["eef"], rec[w]["body_names"])
        if verdict != "clean":
            r["physics_check"] = {"verdict": verdict, "hits": hits}
        if r["success"] and verdict == "ejection":
            r.update(success=False, ejected=True)  # a physics glitch reached the goal: not a success, scores 0
        if r.get("ejected"):
            r["score"] = 0.0
        elif objective == "progress":
            r["score"] = progress_score(goal, rec[w], r["success"])
            r["outcome_score"] = outcome_score(r)
        else:
            r["score"] = outcome_score(r)
        out[w] = (r, rec[w])
    return out


def save_trajectory(out, row, rec):
    np.savez_compressed(out / "trajectories" / f"attempt{row['attempt']:04d}.npz",
                        state=np.asarray(rec["state"], dtype=np.float32), action=np.asarray(rec["action"], dtype=np.float32),
                        body_pos=np.asarray(rec["body_pos"], dtype=np.float32), eef=np.asarray(rec["eef"], dtype=np.float32),
                        body_names=np.asarray(rec["body_names"]), u=np.asarray(row["u"], dtype=np.float32),
                        success=row["success"])


def make_plan(a):
    suite, task, scene = a.scene.split(":")
    # scene ids below FRESH_BASE are the official benchmark scenes, the test set: never search them
    assert int(scene) >= FRESH_BASE, f"{a.scene}: official benchmark scene; use a fresh layout"
    if a.method == "resample":
        return ResamplePlan(suite, int(task), int(scene), a.budget)
    dim = a.dirs * a.phase_blocks + (a.temperature == "knob")
    if a.min_restart_evals:
        return LongRestartPlan(suite, int(task), int(scene), a.budget, a.budget + 1, a.seed, a.stream, a.method, dim,
                               min_evals=a.min_restart_evals)
    return ScenePlan(suite, int(task), int(scene), a.budget, a.budget + 1, a.seed, a.stream, a.method, dim)


def protocol_of(a):
    protocol = {"scene": a.scene, "method": a.method, "dirs": 0 if a.method == "resample" else a.dirs,
                "temperature": a.temperature, "budget": a.budget, "objective": a.objective,
                "basis_per_restart": a.method != "resample" and not a.same_basis, "workers": a.workers,
                "replan": a.replan, "seed": a.seed, "stream": a.stream, "temp_span": TEMP_SPAN}
    if a.phase_blocks > 1:  # only then, so the trials logged before the option existed still resume
        protocol["phase_blocks"] = a.phase_blocks
    if a.min_restart_evals:  # likewise
        protocol["min_restart_evals"] = a.min_restart_evals
    if a.objective.startswith("milestone"):
        protocol.update(milestone_reach=MILESTONE_REACH, distractor_factor=DISTRACTOR_FACTOR)
    return protocol


def main(a):
    out = Path(a.output)
    (out / "trajectories").mkdir(parents=True, exist_ok=True)
    a.temperature = a.temperature if a.temperature == "knob" else float(a.temperature)
    assert not (a.method == "resample" and a.temperature == "knob"), "resample has no knobs; give a fixed temperature"
    assert a.method != "resample" or a.phase_blocks == 1, "resample has no knobs to split into phases"
    assert a.method == "dycors" or not a.min_restart_evals, "only DYCORS restarts"
    protocol = protocol_of(a)
    path = out / "protocol.json"
    if path.exists():
        assert json.loads(path.read_text()) == json.loads(json.dumps(protocol)), "Protocol changed; use a new output directory"
    else:
        path.write_text(json.dumps(protocol, indent=2))
    plan = make_plan(a)
    log = out / "episodes.jsonl"
    rows = [json.loads(l) for l in log.read_text().splitlines()] if log.exists() else []
    milestone, novelty = a.objective.startswith("milestone"), a.objective in ("novelty", "milestone-novelty")
    next_round, last, kept = 0, None, []  # kept: paths of the novel successes so far (novelty objectives)
    for i, r in enumerate(rows):  # replay: rebuild the plan state that produced the log
        if last is not None and r["round"] != last:
            if milestone:
                rescore(plan, rows[:i], novelty)
            plan.end_round()
        assert r["restart"] == plan.restart, f"replay diverged at evaluation {r['attempt']}"
        plan.record(np.asarray(r["u"]), r["proposal"], r["score"], r["success"], replay=True)
        if r.get("novel"):
            kept.append(resample_path(r["eef_path"]))
        last, next_round = r["round"], r["round"] + 1
    if rows:
        if milestone:
            rescore(plan, rows, novelty)
        plan.end_round()
    activate("libero_pro")
    client = PolicyClient(a.port)
    policy = {k: client.metadata.get(k) for k in ("checkpoint", "expert_weights", "adapter")}
    if (out / "policy.json").exists():  # one policy per trial: scores only compare for the same weights
        assert json.loads((out / "policy.json").read_text()) == policy, f"a different policy is serving ({policy})"
    else:
        (out / "policy.json").write_text(json.dumps(policy, indent=2))
    pool = SimulationPool(a.workers, "libero_pro")
    suite, task, scene = plan.suite, plan.task, plan.scene
    started = time.perf_counter()
    try:
        while not plan.done:
            t0 = time.perf_counter()
            jobs = []
            for i, (x, info) in enumerate(plan.propose(a.workers)):
                job = {"suite": suite, "task_id": task, "episode": scene, "attempt": plan.evals + i,
                       "scene_file": str((ROOT / f"scenes/{suite}-{task}-fresh.npz").resolve()), "scene_index": scene - FRESH_BASE}
                if a.method == "resample":
                    entry = {"kind": "resample", "scale": float(a.temperature), "z": None, "basis": None}
                else:
                    z, s = knob_values(x, a.dirs, a.temperature, a.phase_blocks)
                    entry = {"kind": "knob", "z": z, "scale": s, "blocks": a.phase_blocks,
                             "basis": BASIS_SEED + (0 if a.same_basis else plan.restart)}
                jobs.append({"worker": i, "u": np.asarray(x), "info": info, "job": job, **entry})
            for retry in range(4):
                try:
                    results = run_round(pool, client, jobs, a.seed, a.replan,
                                        a.objective if a.objective in ("outcome", "progress") else "progress")
                    break
                except Exception as exc:
                    # rebuild the pool and redo the same round; its decisions are fixed, so the result equals an
                    # uninterrupted run
                    if not worker_failure(exc) or retry == 3:
                        raise
                    print(json.dumps({"worker_crash": repr(exc), "retry": retry + 1}), flush=True)
                    pool.close()
                    pool = SimulationPool(a.workers, "libero_pro")
            seconds = time.perf_counter() - t0
            history = milestone_counts(rows) if milestone else None  # the evaluations before this round
            with log.open("a", encoding="utf-8") as f:
                for j in jobs:
                    r, rec = results[j["worker"]]
                    if novelty and r["success"]:
                        r["novel"] = is_novel(r["eef_path"], kept)
                        if r["novel"]:
                            kept.append(resample_path(r["eef_path"]))
                        else:
                            r["score"] = DUPLICATE_SCORE
                    if milestone:
                        r["score"] = row_score(r, *history, novelty)
                    row = {"suite": suite, "task": task, "scene": scene, "attempt": j["job"]["attempt"],
                           "restart": plan.restart, "round": next_round, "u": j["u"].tolist(), "proposal": j["info"],
                           "basis": j["basis"], "scale": j["scale"], "round_seconds": round(seconds, 2),
                           **{k: v for k, v in r.items() if k != "instruction"}}
                    plan.record(j["u"], j["info"], r["score"], r["success"])
                    save_trajectory(out, row, rec)
                    f.write(json.dumps(row) + "\n")
                    rows.append(row)
            if milestone:
                rescore(plan, rows, novelty)
            plan.end_round()
            next_round += 1
            msg = {"round": next_round, "evaluations": plan.evals, "successes": plan.successes,
                   "restarts": plan.restart, "best": round(float(plan.best_overall), 3),
                   "round_seconds": round(seconds, 1), "seconds": round(time.perf_counter() - started, 1)}
            print(json.dumps(msg), flush=True)
            (out / "status.json").write_text(json.dumps(msg, indent=2))
    finally:
        pool.close()
    (out / "completion.json").write_text(json.dumps({"evaluations": plan.evals, "successes": plan.successes}))
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scene", required=True, help="suite:task:scene, a fresh layout, e.g. libero_spatial_swap:7:1116")
    p.add_argument("--method", choices=["resample", "random", "dycors"], default="dycors")
    p.add_argument("--dirs", type=int, default=8, help="noise directions (8 = production)")
    p.add_argument("--temperature", default="1.0", help="'knob' (one more coordinate, s = 1 + 0.5 u) or a fixed scale")
    p.add_argument("--budget", type=int, default=1000)
    p.add_argument("--objective", choices=["outcome", "progress", "novelty", "milestone", "milestone-novelty"],
                   default="progress",
                   help="novelty: progress, but a success within 2 cm RMS of an earlier one scores 0.5 (valuable = new); "
                        "milestone: rarity-weighted goal milestones, a wrong item carried halves the score")
    p.add_argument("--same-basis", action="store_true", help="keep basis seed 20261019 at every restart")
    p.add_argument("--phase-blocks", type=int, default=1,
                   help="separate blocks of --dirs knobs for approach / carry / next approach ... (1 = one shared code)")
    p.add_argument("--min-restart-evals", type=int, default=0,
                   help="DYCORS restarts only after this many evaluations in the current restart; before that a step "
                        "size at its floor resets to its initial value (0 = production: restart at the floor)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--replan", type=int, default=5)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--stream", type=int, default=0, help="a second, independent optimizer run on the same scene: 1, 2, ...")
    p.add_argument("--port", type=int, default=8780)
    p.add_argument("--output", required=True)
    main(p.parse_args())
