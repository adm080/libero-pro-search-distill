"""Experiment 1a: a full DYCORS run per starting scene of one task, with data capture.

Each scene is its own deterministic black-box problem: pi0.5's base sampling noise
is fixed per (scene, replanning index), so a decision x (8 noise knobs) always gives
the same episode. DYCORS (outcome RBF surface, Regis & Shoemaker candidate rule)
starts from x = 0 (the unmodified policy) and runs until `--target` successes or
`--budget` tries. Every episode's state/action trajectory is saved; successful
episodes are saved in full (both camera views at every control step) as training
data for experiment 1b. Resumable from episodes.jsonl.

Experiment 2: with --scene-file (make_fresh_scenes.py), the scenes are fresh layouts
drawn by the task's own placement sampler; fresh scene k has id FRESH_BASE + k so it
never collides with an official scene index. --window limits the search to the first
W unfinished scenes, so a run stopped at a deadline leaves finished scenes, not
hundreds of half-searched ones.

Suite runs (one task per run, budget spread by expected value): --max-tries caps the
task's total tries, and --give-up-after stops a task with no success after that many
tries (the noise lever cannot reach every task).
"""
import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import time

import numpy as np

from steer_sim import SimulationPool, activate, max_steps
from steer_episodes import PolicyClient, noise_from_z, decode, lever_dim, outcome_score
from steer_memory import OutcomeMemory, TaskOptimizer
from ejection_filter import ejection_check


FRESH_BASE = 1000  # fresh scene k is scene id 1000 + k; official ids are 0-49


def base_noise(seed, suite, task, scene, query_index):
    h = int(hashlib.sha256(f"{seed}/{suite}/{task}/{scene}".encode()).hexdigest()[:8], 16)
    return np.random.default_rng([h, query_index]).standard_normal((50, 32)).astype(np.float32)


class SceneSearch:
    def __init__(self, scene, dim, budget, target, seed, ridge):
        self.scene, self.dim, self.budget, self.target = scene, dim, budget, target
        self.memory = OutcomeMemory(dim, context_scale=1.0, ridge=ridge)
        rng = np.random.default_rng(int(hashlib.sha256(f"{seed}/scene/{scene}".encode()).hexdigest()[:8], 16))
        self.opt = TaskOptimizer(dim, budget, rng)
        self.attempts = self.successes = 0
        self.first_success = None

    @property
    def done(self):
        return self.successes >= self.target or self.attempts >= self.budget

    def propose(self):
        if self.attempts == 0:
            return np.zeros(self.dim), {"rule": "identity"}
        weight = self.opt.weights[(self.attempts - 1) % len(self.opt.weights)]
        u, info = self.memory.propose("scene", np.zeros(1), self.opt, weight)
        return u, {"rule": "dycors", **info}

    def record(self, u, score, success):
        self.memory.add("scene", np.zeros(1), u, score)
        if self.attempts > 0:
            self.opt.update(score)
        if success and self.first_success is None:
            self.first_success = self.attempts
        self.attempts += 1
        self.successes += int(success)


def run_batch(pool, client, group, args, instruction_cache):
    size = len(pool.connections)
    jobs = [{"suite": args.suite, "task_id": args.task, "episode": g["scene"], "attempt": g["attempt"]} for g in group]
    if args.scene_file:
        for job in jobs:
            job["scene_file"], job["scene_index"] = str(Path(args.scene_file).resolve()), job["episode"] - FRESH_BASE
    prepared = pool.call("prepare", {i: (jobs[i], args.seed) for i in range(len(group))})
    obs = {i: prepared[i]["observation"] for i in prepared}
    instruction = prepared[0]["instruction"]
    instruction_cache["instruction"] = instruction
    rec = {i: {"image": [], "wrist": [], "state": [], "action": [], "body_pos": [prepared[i]["bodies"]["pos"]],
               "eef": [prepared[i]["bodies"]["eef"]], "body_names": prepared[i]["bodies"]["names"]} for i in prepared}
    success = {i: False for i in prepared}
    limit = max_steps(args.suite)
    for query_index, step in enumerate(range(0, limit, args.replan)):
        active = [i for i in prepared if not success[i]]
        if not active:
            break
        fill = active[0]
        idx = [i if i in active else fill for i in range(size)]
        batch = {k: np.stack([obs[j][k] for j in idx]) for k in ["image", "wrist_image", "state"]}
        noise = np.stack([noise_from_z(group[j]["decision"]["noise_z"], query_index,
                                       base_noise(args.seed, args.suite, args.task, group[j]["scene"], query_index))
                          for j in idx])
        pred = client.infer(batch, [instruction] * size, [0] * size, noise)
        for tick in range(args.replan):
            moving = [i for i in active if not success[i] and step + tick < limit]
            if not moving:
                break
            for i in moving:
                rec[i]["image"].append(obs[i]["image"])
                rec[i]["wrist"].append(obs[i]["wrist_image"])
                rec[i]["state"].append(obs[i]["state"])
                rec[i]["action"].append(pred["actions"][i][tick])
            results = pool.call("step", {i: pred["actions"][i][tick] for i in moving})
            for i, result in results.items():
                obs[i] = result["observation"]
                success[i] = result["success"]
                rec[i]["body_pos"].append(result["bodies"]["pos"])
                rec[i]["eef"].append(result["bodies"]["eef"])
    final = pool.call("progress", {i: None for i in prepared})
    out = []
    for i, g in enumerate(group):
        goal = final[i]["goal"]
        distances = [x["xy_distance"] for x in goal if x["xy_distance"] is not None and not x["satisfied"]]
        r = {"scene": g["scene"], "attempt": g["attempt"], "u": g["u"].tolist(), "proposal": g["proposal"],
             "success": bool(success[i]), "steps": len(rec[i]["action"]),
             "goal_fraction": float(np.mean([x["satisfied"] for x in goal])) if goal else float(success[i]),
             "min_unsatisfied_xy_distance": float(min(distances)) if distances else 0.0,
             "initial_observation_sha256": prepared[i]["initial_observation_sha256"]}
        verdict, hits = ejection_check(rec[i]["body_pos"], rec[i]["eef"], rec[i]["body_names"])
        if verdict != "clean":
            r["physics_check"] = {"verdict": verdict, "hits": hits}
        if r["success"] and verdict == "ejection":
            # a physics glitch reached the goal: a failure for the search (score 0, so DYCORS does not
            # centre on the exploit) and not training data
            r.update(success=False, ejected=True)
        r["score"] = 0.0 if r.get("ejected") else outcome_score(r)
        out.append((r, rec[i]))
    return out


def save_episode(out, r, rec, instruction):
    name = f"scene{r['scene']:02d}_attempt{r['attempt']:03d}"
    traj = {"state": np.asarray(rec["state"], dtype=np.float32), "action": np.asarray(rec["action"], dtype=np.float32),
            "u": np.asarray(r["u"], dtype=np.float32), "success": r["success"]}
    if "body_pos" in rec:  # body tracks make later audits replay-free
        traj.update(body_pos=np.asarray(rec["body_pos"], dtype=np.float32), eef=np.asarray(rec["eef"], dtype=np.float32),
                    body_names=np.asarray(rec["body_names"]))
    np.savez_compressed(out / "trajectories" / f"{name}.npz", **traj)
    if r["success"] or r.get("ejected"):
        # flagged episodes are kept for inspection, outside the folder training reads
        folder = out / ("successes" if r["success"] else "successes-ejected")
        folder.mkdir(exist_ok=True)
        np.savez_compressed(folder / f"{name}.npz", image=np.asarray(rec["image"], dtype=np.uint8),
                            wrist=np.asarray(rec["wrist"], dtype=np.uint8), instruction=np.asarray(instruction), **traj)


def report(out, searches, args):
    lines = [f"# Per-scene DYCORS: {args.suite} task {args.task}", "",
             f"Lever: 8 noise knobs; fixed base noise per scene (deterministic objective); "
             f"stop at {args.target} successes or {args.budget} tries; {args.replan} actions per replan.", "",
             "| Scene | Plain pi0.5 (x = 0) | Tries | Successes | First success at try |", "|---:|:---:|---:|---:|---:|"]
    rows = [json.loads(l) for l in (out / "episodes.jsonl").read_text().splitlines()]
    for s in searches.values():
        base = [r for r in rows if r["scene"] == s.scene and r["attempt"] == 0]
        b = ("success" if base and base[0]["success"] else "fail") if base else "-"
        lines.append(f"| {s.scene} | {b} | {s.attempts} | {s.successes} | "
                     f"{s.first_success if s.first_success is not None else '-'} |")
    solved = sum(1 for s in searches.values() if s.successes > 0)
    lines += ["", f"Scenes with at least one success: {solved}/{len(searches)}; "
                  f"plain pi0.5 succeeded in {sum(1 for r in rows if r['attempt'] == 0 and r['success'])}/{len(searches)}; "
                  f"total tries {len(rows)}; successful episodes saved {sum(r['success'] for r in rows)}."]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return lines


def main(args):
    out = Path(args.output)
    for d in ["", "trajectories", "successes"]:
        (out / d).mkdir(parents=True, exist_ok=True)
    dim = lever_dim("noise")
    protocol = {k: v for k, v in vars(args).items()
                if k != "port" and not (k in ("max_tries", "give_up_after") and not v)}
    p = out / "protocol.json"
    if p.exists():
        assert json.loads(p.read_text()) == protocol, "Protocol changed; use a new output directory"
    else:
        p.write_text(json.dumps(protocol, indent=2))
    searches = {s: SceneSearch(s, dim, args.budget, args.target, args.seed, args.ridge) for s in args.scenes}
    rows_path = out / "episodes.jsonl"
    if rows_path.exists():
        for line in rows_path.read_text().splitlines():
            r = json.loads(line)
            searches[r["scene"]].record(np.asarray(r["u"]), r["score"], r["success"])
    activate("libero_pro")
    client = PolicyClient(args.port)
    pool = SimulationPool(args.batch_size, "libero_pro")
    cache = {}
    started = time.perf_counter()
    try:
        while True:
            tried = sum(s.attempts for s in searches.values())
            if args.max_tries and tried >= args.max_tries:
                break
            if args.give_up_after and tried >= args.give_up_after and not any(s.successes for s in searches.values()):
                break
            pending = [s for s in searches.values() if not s.done]  # in --scenes order
            if args.window:
                pending = pending[:args.window]
            ready = sorted(pending, key=lambda s: (s.attempts, s.scene))
            if not ready:
                break
            group = []
            for s in ready[:args.batch_size]:
                u, info = s.propose()
                group.append({"scene": s.scene, "attempt": s.attempts, "u": np.asarray(u),
                              "proposal": info, "decision": decode("noise", u)})
            results = run_batch(pool, client, group, args, cache)
            with rows_path.open("a", encoding="utf-8") as f:
                for r, rec in results:
                    searches[r["scene"]].record(np.asarray(r["u"]), r["score"], r["success"])
                    save_episode(out, r, rec, cache.get("instruction", ""))
                    f.write(json.dumps(r) + "\n")
            n = sum(s.attempts for s in searches.values())
            msg = {"tries": n, "scenes_done": sum(s.done for s in searches.values()),
                   "scenes_solved": sum(s.successes > 0 for s in searches.values()),
                   "successes": sum(s.successes for s in searches.values()),
                   "batch_successes": sum(r["success"] for r, _ in results),
                   "seconds": round(time.perf_counter() - started, 1)}
            print(json.dumps(msg), flush=True)
            (out / "status.json").write_text(json.dumps(msg, indent=2))
    finally:
        pool.close()
    print("\n".join(report(out, searches, args)), flush=True)
    (out / "completion.json").write_text(json.dumps({"tries": sum(s.attempts for s in searches.values())}))
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--suite", default="libero_spatial_swap")
    p.add_argument("--task", type=int, default=1)
    p.add_argument("--scenes", type=int, nargs="+", default=list(range(30)))
    p.add_argument("--budget", type=int, default=200)
    p.add_argument("--target", type=int, default=3)
    p.add_argument("--ridge", type=float, default=1e-4)
    p.add_argument("--replan", type=int, default=5)
    p.add_argument("--scene-file", default=None, help="fresh layouts (make_fresh_scenes.py); scene ids start at 1000")
    p.add_argument("--window", type=int, default=0, help="search only the first W unfinished scenes (0 = all)")
    p.add_argument("--max-tries", type=int, default=0, help="stop the run after this many tries in total (0 = no cap)")
    p.add_argument("--give-up-after", type=int, default=0, help="stop if no success after this many tries (0 = never)")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--port", type=int, default=8767)
    p.add_argument("--output", required=True)
    main(p.parse_args())
