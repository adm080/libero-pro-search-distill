"""Long DYCORS runs on single scenes that the short search could not solve.

Regis & Shoemaker's DYCORS (2013) with independent restarts, over the 8 noise knobs. Each scene is the
same deterministic black-box problem as in scene_dycors.py (same base noise, same outcome score):
  - initial design: a symmetric Latin hypercube of 2(d+1) = 18 points in [-1, 1]^8 (restart 0 also
    starts with x = 0, plain pi0.5), so the cubic RBF's linear tail is well-posed from the first fit;
  - DYCORS steps: 100d candidates around the restart's best point; each coordinate is perturbed with
    probability phi(n) = max(phi0 (1 - ln(n - n0 + 1) / ln(N - n0)), 1/d), phi0 = min(20/d, 1), where N
    is the budget left when the restart began; Gaussian steps of sigma (0.2 of the box width at the
    start); candidates ranked by the RBF prediction and the distance to evaluated points, with weights
    cycling 0.3, 0.5, 0.8, 0.95; sigma doubles after 3 improvements in a row and halves after
    max(5, d) = 8 failures in a row;
  - restart when sigma reaches its minimum (6 halvings): a new Latin hypercube, a fresh surrogate,
    counters and step size (independent restarts, as in LMSRBF/DYCORS); every evaluation stays in the log;
  - stop at --target successes or --budget evaluations.
One policy query takes ~0.7 s, so evaluations run in synchronous rounds across the simulators (several
candidates per scene per round; the distance to the round's earlier picks keeps a batch spread out, as
in parallel DYCORS); the step-size counters advance once per evaluation. Resumable: proposals are
seeded by (stream, scene, restart, proposal index) and the log is replayed on start.

Sharing a scene between PCs: a second run of the same scene with --stream 1 draws its own designs and
restarts (independent restarts, as DYCORS's restarts already are) and skips x = 0. A file
<output>/stop_after.json, {"<scene tag>": N}, read every round, ends that scene at N evaluations, so the
first run can hand half of its remaining budget to the second.

Control: --method random proposes x uniformly in [-1, 1]^8 (after x = 0, as DYCORS starts), with no
surrogate, design or restarts, on the same scene, objective and budget.

--basis-per-restart: restart r searches the 8 noise directions of basis seed 20261019 + r instead of the same
8 every time. A restart already starts a fresh surrogate, so it simply becomes a new 8-D slice of the noise
space; when one slice holds no success, the next restart looks somewhere else rather than re-searching it.

--phase-blocks K (2026-10-24, the user's point that one shared set of knobs for every replanning query is too
little): the decision has K blocks of 8 knobs and each query uses the block of the phase the robot is in, read from
the gripper commands already executed: 0 = first approach, 1 = first carry, 2 = second approach, ... (a phase starts
when the gripper closes or releases), capped at K - 1. So the approach and the carry are steered separately; one
shared code has to make every query of an episode lean the right way at once (by Wendel's theorem a 9-dimensional
code can satisfy ~18 independent sign constraints at even odds, 44 at 2e-5). DYCORS runs in 8K dimensions with the
paper's settings for that size (design 2(8K+1) points, phi0 = min(20/d, 1), tau_fail = max(5, d)). K = 1 is the
original shared code.
"""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

from analyze_failures import carried
from scene_dycors import FRESH_BASE, base_noise, save_episode
from steer_episodes import PolicyClient, noise_from_z, outcome_score
from steer_memory import ResponseSurface
from ejection_filter import ejection_check
from steer_sim import SimulationPool, activate, max_steps

ROOT = Path(__file__).resolve().parent
DIM = 8
BASIS_SEED = 20261019  # steer_episodes.noise_basis default
WEIGHTS = (0.3, 0.5, 0.8, 0.95)
SIGMA_INIT, HALVINGS, SIGMA_MAX = 0.2, 6, 1.0
TAU_SUCCESS, TAU_FAIL = 3, max(5, DIM)
SHORT = {"libero_spatial_swap": "spatial", "libero_object_swap": "object", "libero_goal_swap": "goal",
         "libero_10_swap": "long"}


def slhd(n, d, rng):
    """Symmetric Latin hypercube in [-1, 1]^d (pySOT's construction), full rank with a linear tail."""
    for _ in range(100):
        pts = np.zeros((n, d))
        pts[:, 0] = np.arange(1, n + 1)
        half = n // 2
        if n % 2:
            pts[half, :] = half + 1
        for j in range(1, d):
            for i in range(half):
                pts[i, j] = n - i if rng.random() < 0.5 else i + 1
            rng.shuffle(pts[:half, j])
        for i in range(n - half, n):
            pts[i, :] = n + 1 - pts[n - 1 - i, :]
        X = 2 * (pts - 1) / (n - 1) - 1
        if np.linalg.matrix_rank(np.hstack([np.ones((n, 1)), X])) == d + 1:
            return X[rng.permutation(n)]
    raise RuntimeError("no full-rank symmetric Latin hypercube found")


class ScenePlan:
    """One scene's DYCORS state: restarts, design queue, surrogate data and step-size counters."""

    def __init__(self, suite, task, scene, budget, target, seed, stream=0, method="dycors", dim=DIM):
        self.method = method
        self.dim, self.tau_fail = dim, max(5, dim)
        self.suite, self.task, self.scene = suite, task, scene
        self.budget, self.target, self.seed, self.stream = budget, target, seed, stream
        self.cap = budget
        self.tag = f"{SHORT[suite]}-{task}-{scene}"
        self.evals = self.successes = 0
        self.success_evals = []
        self.best_overall = -np.inf
        self.restart = -1
        self.restart_starts = []
        self._new_restart()

    def rng(self, *parts):
        h = int(hashlib.sha256(f"{self.seed}/{self.suite}/{self.task}/{self.scene}".encode()).hexdigest()[:8], 16)
        return np.random.default_rng([h, self.stream, self.restart, *parts])

    def _new_restart(self):
        self.restart += 1
        self.restart_starts.append(self.evals)
        first = self.restart == 0 and self.stream == 0  # x = 0 (plain pi0.5) once per scene
        self.design = ([np.zeros(self.dim)] if first else []) + list(slhd(2 * (self.dim + 1), self.dim, self.rng(0)))
        self.n0 = len(self.design)
        self.horizon = self.budget - self.evals
        self.X, self.y = [], []
        self.sigma, self.succ, self.fail, self.best = SIGMA_INIT, 0, 0, -np.inf
        self.proposals = 0
        self.restart_due = False

    @property
    def done(self):
        return self.successes >= self.target or self.evals >= min(self.budget, self.cap)

    def propose(self, k):
        """Up to k decisions for one round: the rest of the design first, then DYCORS candidates."""
        k = min(k, min(self.budget, self.cap) - self.evals)
        if self.method == "random":
            picks = []
            for _ in range(max(k, 0)):
                first = self.evals + len(picks) == 0 and self.stream == 0
                x = np.zeros(self.dim) if first else self.rng(2, self.proposals).uniform(-1, 1, self.dim)
                if not first:
                    self.proposals += 1
                picks.append((x, {"phase": "random" if not first else "design"}))
            return picks
        picks = []
        while len(picks) < k and self.design:
            picks.append((self.design.pop(0), {"phase": "design"}))
        if picks or k <= 0:
            return picks  # the surrogate is fitted once the whole design is evaluated
        X, y = np.asarray(self.X), np.asarray(self.y)
        surface = ResponseSurface(ridge=1e-6).fit(X, y)
        incumbent = X[int(np.argmax(y))]
        for _ in range(k):
            picks.append(self._dycors_point(surface, X, incumbent, [p for p, _ in picks]))
        return picks

    def _dycors_point(self, surface, X, incumbent, pending):
        n = len(X) + len(pending)
        span = max(self.horizon - self.n0, 2)
        phi = max(min(20 / self.dim, 1.0) * (1 - math.log(n - self.n0 + 1) / math.log(span)), 1 / self.dim)
        rng = self.rng(1, self.proposals)
        count = min(100 * self.dim, 5000)
        C = np.repeat(incumbent[None], count, axis=0)
        mask = rng.random((count, self.dim)) < phi
        empty = ~mask.any(axis=1)
        mask[empty, rng.integers(0, self.dim, empty.sum())] = True
        C = np.where(mask, C + rng.standard_normal((count, self.dim)) * self.sigma * 2.0, C)  # box width is 2
        C = np.where(C > 1, 2 - C, C)
        C = np.where(C < -1, -2 - C, C)
        C = np.clip(C, -1, 1)
        pred = surface.predict(C)
        P = np.vstack([X] + ([np.asarray(pending)] if pending else []))
        dist = np.sqrt(((C[:, None, :] - P[None]) ** 2).sum(-1)).min(axis=1)
        vs = (pred.max() - pred) / np.ptp(pred) if np.ptp(pred) > 1e-12 else np.zeros(count)
        vd = (dist.max() - dist) / np.ptp(dist) if np.ptp(dist) > 1e-12 else np.zeros(count)
        w = WEIGHTS[self.proposals % len(WEIGHTS)]
        best = int(np.argmin(w * vs + (1 - w) * vd))
        self.proposals += 1
        return C[best], {"phase": "dycors", "weight": w, "sigma": self.sigma, "phi": phi,
                         "predicted": float(pred[best]), "distance": float(dist[best])}

    def record(self, x, info, score, success, replay=False):
        if self.method == "random":
            if replay and info["phase"] == "random":
                self.proposals += 1
            self.X.append(np.asarray(x, dtype=np.float64))
            self.y.append(float(score))
            self.evals += 1
            if success:
                self.successes += 1
                self.success_evals.append(self.evals - 1)
            self.best_overall = max(self.best_overall, score)
            return
        if replay:  # rebuild the state that produced this row
            if info["phase"] == "design":
                assert np.allclose(self.design.pop(0), x), "log does not match the regenerated design"
            else:
                self.proposals += 1
        self.X.append(np.asarray(x, dtype=np.float64))
        self.y.append(float(score))
        self.evals += 1
        if success:
            self.successes += 1
            self.success_evals.append(self.evals - 1)
        self.best_overall = max(self.best_overall, score)
        if info["phase"] == "dycors":
            if score > self.best + 1e-3:
                self.succ, self.fail = self.succ + 1, 0
            else:
                self.succ, self.fail = 0, self.fail + 1
            if self.succ >= TAU_SUCCESS:
                self.sigma, self.succ = min(2 * self.sigma, SIGMA_MAX), 0
            if self.fail >= self.tau_fail:
                self.sigma, self.fail = self.sigma / 2, 0
                if self.sigma <= SIGMA_INIT / 2 ** HALVINGS * (1 + 1e-9):
                    self.restart_due = True
        self.best = max(self.best, score)

    def end_round(self):
        if self.restart_due and not self.done:
            self._new_restart()


def progress_score(goal, rec, success):
    """--objective progress. Success 1; otherwise 0.9 x the mean progress over the goal predicates: a satisfied one
    counts 1; an open / close / turn-on one 0.9 (1 - its remaining joint fraction); an on / in one
    0.9 (0.6 closeness of its object to the target + 0.25 if that object was carried + 0.15 how close the gripper
    came to it). Closeness and reach mix a short and a long length scale (4 / 20 cm, 3 / 15 cm), so tries that end
    30 cm away still rank. Why: outcome_score is flat on most never-solved tasks (the wrong object taken, a fixture
    goal with no distance, a target 35 cm off), and DYCORS on a flat score is a random search. Label only."""
    if success:
        return 1.0
    if not goal:
        return 0.0
    pos, eef = np.asarray(rec["body_pos"], dtype=np.float64), np.asarray(rec["eef"], dtype=np.float64)
    closed = np.asarray(rec["action"])[:, -1] > 0 if len(rec["action"]) else np.zeros(0, dtype=bool)
    idx = {str(n): i for i, n in enumerate(rec["body_names"])}
    q = []
    for g in goal:
        p = g["predicate"]
        if g["satisfied"]:
            q.append(1.0)
        elif g.get("joint_remaining") is not None:
            q.append(0.9 * (1 - g["joint_remaining"]))
        elif len(p) == 3 and p[1] in idx and g["xy_distance"] is not None:
            i, d = idx[p[1]], g["xy_distance"]
            closeness = 0.5 * math.exp(-d / 0.04) + 0.5 * math.exp(-d / 0.20)
            lifted = float(carried(pos, eef, closed, i).any()) if len(closed) > 1 else 0.0
            r = float(np.linalg.norm(pos[:, i, :] - eef, axis=1).min())
            reach = 0.5 * math.exp(-r / 0.03) + 0.5 * math.exp(-r / 0.15)
            q.append(0.9 * (0.6 * closeness + 0.25 * lifted + 0.15 * reach))
        else:
            q.append(0.0)
    return 0.9 * float(np.mean(q))


def phase_of(actions, blocks):
    """Knob block for the next query (--phase-blocks): 0 = first approach, 1 = first carry, 2 = second approach, ...
    from the executed gripper commands (closed while the gripper value is > 0), capped at blocks - 1."""
    if blocks <= 1 or not len(actions):
        return 0
    closed = [float(a[-1]) > 0 for a in actions]
    releases = sum(1 for a, b in zip(closed, closed[1:]) if a and not b)
    return min(2 * releases + int(closed[-1]), blocks - 1)


def knob_block(job, phase):
    """The decision's 8 knobs for this phase (the whole decision when it has one block)."""
    blocks = job.get("blocks", 1)
    return job["decision"] if blocks == 1 else job["decision"].reshape(blocks, -1)[phase]


def run_round(pool, client, jobs, seed, replan, objective="outcome"):
    """One episode per job, in lockstep on the simulators named by job['worker']."""
    size = len(pool.connections)
    by_worker = {j["worker"]: j for j in jobs}
    prepared = pool.call("prepare", {w: (j["job"], seed) for w, j in by_worker.items()})
    obs = {w: prepared[w]["observation"] for w in prepared}
    prompt = {w: prepared[w]["instruction"] for w in prepared}
    limit = {w: max_steps(by_worker[w]["job"]["suite"]) for w in prepared}
    rec = {w: {"image": [], "wrist": [], "state": [], "action": [], "body_pos": [prepared[w]["bodies"]["pos"]],
               "eef": [prepared[w]["bodies"]["eef"]], "body_names": prepared[w]["bodies"]["names"]} for w in prepared}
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
        noise = np.stack([noise_from_z(knob_block(by_worker[w], current[w]), query,
                                       base_noise(seed, by_worker[w]["job"]["suite"], by_worker[w]["job"]["task_id"],
                                                  by_worker[w]["job"]["episode"], query), by_worker[w]["basis"])
                          for w in idx])
        pred = client.infer(batch, [prompt[w] for w in idx], [0] * size, noise)
        for tick in range(replan):
            moving = [w for w in active if not success[w] and step[w] < limit[w]]
            if not moving:
                break
            for w in moving:
                rec[w]["image"].append(obs[w]["image"])
                rec[w]["wrist"].append(obs[w]["wrist_image"])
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
        r = {"success": bool(success[w]), "steps": len(rec[w]["action"]),
             "goal_fraction": float(np.mean([g["satisfied"] for g in goal])) if goal else float(success[w]),
             "min_unsatisfied_xy_distance": float(min(distances)) if distances else 0.0,
             "goal": goal,  # per predicate: satisfied, object-to-target xy distance, remaining joint fraction
             **({"phase_queries": [phases[w].count(k) for k in range(by_worker[w]["blocks"])]}
                if by_worker[w].get("blocks", 1) > 1 else {}),
             "initial_observation_sha256": prepared[w]["initial_observation_sha256"], "instruction": prompt[w]}
        verdict, hits = ejection_check(rec[w]["body_pos"], rec[w]["eef"], rec[w]["body_names"])
        if verdict != "clean":
            r["physics_check"] = {"verdict": verdict, "hits": hits}
        if r["success"] and verdict == "ejection":
            # a physics glitch reached the goal: a failure for the search (score 0) and not training data;
            # save_episode keeps it under successes-ejected/
            r.update(success=False, ejected=True)
        if r.get("ejected"):
            r["score"] = 0.0
        elif objective == "progress":
            r["score"] = progress_score(goal, rec[w], r["success"])
            r["outcome_score"] = outcome_score(r)  # kept for comparison with runs that searched on it
        else:
            r["score"] = outcome_score(r)
        out[w] = (r, rec[w])
    return out


def report(out, plans, a):
    lines = ["# Long DYCORS on scenes where plain pi0.5 fails", "",
             f"Symmetric Latin hypercube (2(d+1) = {2 * (DIM * a.phase_blocks + 1)} points) + DYCORS, restart when sigma "
             f"reaches its minimum; "
             f"budget {a.budget} evaluations, stop at {a.target} successes; {DIM * a.phase_blocks} noise knobs"
             f"{f' ({a.phase_blocks} phase blocks)' if a.phase_blocks > 1 else ''}; {a.replan} actions per replan.", "",
             "| Scene | Evaluations | Restarts | Successes (at evaluation) | Best score | Closest miss | Best goal fraction |",
             "|---|---:|---:|---|---:|---:|---:|"]
    for p in plans:
        rows = [json.loads(l) for l in (out / p.tag / "episodes.jsonl").read_text().splitlines()] if \
            (out / p.tag / "episodes.jsonl").exists() else []
        misses = [100 * r["min_unsatisfied_xy_distance"] for r in rows if not r["success"]]
        lines.append(f"| {p.tag} | {p.evals} | {p.restart} | {p.success_evals or 'none'} | "
                     f"{max([r['score'] for r in rows], default=0):.3f} | {min(misses, default=0):.1f} cm | "
                     f"{max([r['goal_fraction'] for r in rows], default=0):.2f} |")
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return lines


def main(a):
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    dim = DIM * a.phase_blocks
    protocol = {"scenes": a.scenes, "budget": a.budget, "target": a.target, "workers": a.workers, "stream": a.stream,
                "method": a.method,
                "replan": a.replan, "seed": a.seed, "dim": dim, "weights": WEIGHTS, "sigma_init": SIGMA_INIT,
                "halvings_before_restart": HALVINGS, "tau_success": TAU_SUCCESS, "tau_fail": max(5, dim),
                "design": "symmetric Latin hypercube, 2(d+1) points"}
    if a.basis_per_restart:  # new keys only when used, so earlier runs still resume against their protocol.json
        protocol["basis_per_restart"] = True
    if a.objective != "outcome":
        protocol["objective"] = a.objective
    if a.phase_blocks > 1:
        protocol["phase_blocks"] = a.phase_blocks
    path = out / "protocol.json"
    if path.exists():
        assert json.loads(path.read_text()) == json.loads(json.dumps(protocol)), "Protocol changed; use a new output directory"
    else:
        path.write_text(json.dumps(protocol, indent=2))
    plans = []
    for spec in a.scenes:
        suite, task, scene = spec.split(":")
        # Scene ids below FRESH_BASE are the official benchmark scenes, the test set: never search them.
        assert int(scene) >= FRESH_BASE or a.allow_official, f"{spec}: official benchmark scene; use a fresh layout"
        plans.append(ScenePlan(suite, int(task), int(scene), a.budget, a.target, a.seed, a.stream, a.method, dim))
    next_round = 0
    for p in plans:
        for d in ["trajectories", "successes"]:
            (out / p.tag / d).mkdir(parents=True, exist_ok=True)
        log = out / p.tag / "episodes.jsonl"
        rows = [json.loads(l) for l in log.read_text().splitlines()] if log.exists() else []
        last = None
        for r in rows:
            if last is not None and r["round"] != last:
                p.end_round()
            assert r["restart"] == p.restart, f"{p.tag}: replay diverged at evaluation {r['attempt']}"
            p.record(np.asarray(r["u"]), r["proposal"], r["score"], r["success"], replay=True)
            last = r["round"]
            next_round = max(next_round, r["round"] + 1)
        if rows:
            p.end_round()
    activate("libero_pro")
    client = PolicyClient(a.port)
    # one policy per run: the scores in the log are only comparable (and the replay only valid) for the same weights
    policy = {k: client.metadata.get(k) for k in ("checkpoint", "expert_weights", "adapter")}
    if (out / "policy.json").exists():
        assert json.loads((out / "policy.json").read_text()) == policy, \
            f"a different policy is serving ({policy}); use a new output directory"
    else:
        (out / "policy.json").write_text(json.dumps(policy, indent=2))
    pool = SimulationPool(a.workers, "libero_pro")
    started = time.perf_counter()
    try:
        while True:
            stop = out / "stop_after.json"
            if stop.exists():  # written by the PC that takes over part of this run's remaining budget
                try:
                    caps = json.loads(stop.read_text())
                    for p in plans:
                        if p.tag in caps and int(caps[p.tag]) != p.cap:
                            p.cap = int(caps[p.tag])
                            print(json.dumps({"stop_after": {p.tag: p.cap}}), flush=True)
                except (OSError, ValueError):
                    pass
            active = [p for p in plans if not p.done]
            if not active:
                break
            share = [a.workers // len(active) + (i < a.workers % len(active)) for i in range(len(active))]
            jobs, worker = [], 0
            for p, k in zip(active, share):
                for x, info in p.propose(k):
                    job = {"suite": p.suite, "task_id": p.task, "episode": p.scene, "attempt": p.evals + len(
                        [j for j in jobs if j["plan"] is p])}
                    if p.scene >= FRESH_BASE:
                        job["scene_file"] = str((ROOT / f"scenes/{p.suite}-{p.task}-fresh.npz").resolve())
                        job["scene_index"] = p.scene - FRESH_BASE
                    jobs.append({"worker": worker + len([j for j in jobs if j["plan"] is p]), "plan": p, "u": x,
                                 "info": info, "job": job, "decision": 3.0 * np.clip(x, -1, 1), "blocks": a.phase_blocks,
                                 "basis": BASIS_SEED + (p.restart if a.basis_per_restart else 0)})
                worker += k
            results = run_round(pool, client, jobs, a.seed, a.replan, a.objective)
            for j in jobs:
                r, rec = results[j["worker"]]
                p = j["plan"]
                row = {"suite": p.suite, "task": p.task, "scene": p.scene, "attempt": j["job"]["attempt"],
                       "restart": p.restart, "round": next_round, "u": j["u"].tolist(), "proposal": j["info"], "basis": j["basis"],
                       **{k: v for k, v in r.items() if k != "instruction"}}
                p.record(j["u"], j["info"], r["score"], r["success"])
                save_episode(out / p.tag, row, rec, r["instruction"])
                with (out / p.tag / "episodes.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
            for p in plans:
                p.end_round()
            next_round += 1
            msg = {"round": next_round, "evaluations": {p.tag: p.evals for p in plans},
                   "successes": {p.tag: p.successes for p in plans}, "restarts": {p.tag: p.restart for p in plans},
                   "best": {p.tag: round(p.best_overall, 3) for p in plans}, "seconds": round(time.perf_counter() - started, 1)}
            print(json.dumps(msg), flush=True)
            (out / "status.json").write_text(json.dumps(msg, indent=2))
    finally:
        pool.close()
    print("\n".join(report(out, plans, a)), flush=True)
    (out / "completion.json").write_text(json.dumps({p.tag: p.evals for p in plans}))
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scenes", nargs="+", required=True, help="suite:task:scene, e.g. libero_object_swap:4:1001")
    p.add_argument("--budget", type=int, default=1000)
    p.add_argument("--target", type=int, default=3)
    p.add_argument("--workers", type=int, default=8, help="simulators; shared equally by the unfinished scenes")
    p.add_argument("--replan", type=int, default=5)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--stream", type=int, default=0, help="second run of the same scene on another PC: 1")
    p.add_argument("--method", choices=["dycors", "random"], default="dycors", help="random: the control, uniform x")
    p.add_argument("--allow-official", action="store_true", help="permit official benchmark scenes (never for training data)")
    p.add_argument("--basis-per-restart", action="store_true",
                   help="each restart searches a new set of 8 noise directions (restart 0 keeps the original basis)")
    p.add_argument("--phase-blocks", type=int, default=1,
                   help="separate 8-knob blocks for approach / carry / next approach ... (1 = one shared block)")
    p.add_argument("--objective", choices=["outcome", "progress"], default="outcome",
                   help="progress: per-predicate partial credit with fixture joints, carrying and reaching (see progress_score)")
    p.add_argument("--port", type=int, default=8766)
    p.add_argument("--output", required=True)
    main(p.parse_args())
