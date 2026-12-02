"""Run batched episodes of the frozen Pi0.5 policy under a per-episode decision x.

A decision is a dict of named levers, all optional:
  state_open  (3,) metres added to the end-effector position the policy *perceives*
              while the gripper is open (approach phase)
  state_closed(3,) the same while the gripper is closed (carry/place phase)
  bias        (3,) added to the translational action command (normalized units)
  noise_z     (k,) unit-sphere coefficients over k fixed Gaussian noise tensors;
              sum_j z_j E_j / |z| is again exactly N(0, I), so every z is a valid
              flow-matching start noise for the policy
The policy weights, images, instruction and gripper decisions are never changed.
"""
import hashlib
import io
import json
import time
import urllib.request

import numpy as np

from steer_sim import max_steps


class PolicyClient:
    def __init__(self, port=8766):
        self.url = f"http://127.0.0.1:{port}"
        self.metadata = json.load(urllib.request.urlopen(self.url, timeout=10))

    def infer(self, obs, prompts, seeds, noise=None):
        buffer = io.BytesIO()
        extra = {} if noise is None else {"noise": np.asarray(noise, dtype=np.float32)}
        np.savez(buffer, **obs, prompt=np.asarray(prompts), seed=np.asarray(seeds), **extra)
        request = urllib.request.Request(self.url + "/infer", data=buffer.getvalue(),
                                         headers={"Content-Type": "application/octet-stream"})
        response = urllib.request.urlopen(request, timeout=300)
        with np.load(io.BytesIO(response.read()), allow_pickle=False) as data:
            return {k: data[k] for k in data.files}


def query_seed(seed, job, step):
    value = f"{seed}/{job['suite']}/{job['task_id']}/{job['episode']}/{job.get('attempt', 0)}/{step}".encode()
    return int.from_bytes(hashlib.blake2b(value, digest_size=8).digest(), "little") % (2**63 - 1)


def noise_basis(k, query_index, basis_seed=20261019):
    """k fixed standard-normal tensors per replanning index, shared by all episodes."""
    rng = np.random.default_rng([basis_seed, query_index, k])
    return rng.standard_normal((k, 50, 32)).astype(np.float32)


def noise_from_z(z, query_index, base_noise, basis_seed=20261019):
    """(eps_base + sum_j z_j E_j) / sqrt(1 + |z|^2): exactly N(0, I) for any fixed z; z = 0 is the base.
    basis_seed picks the k directions E_j (long_dycors.py --basis-per-restart draws a new set per restart)."""
    z = np.asarray(z, dtype=np.float64)
    mixed = base_noise.astype(np.float64) + np.tensordot(z, noise_basis(len(z), query_index, basis_seed).astype(np.float64),
                                                         axes=(0, 0))
    return (mixed / np.sqrt(1 + z @ z)).astype(np.float32)


# Unit-box decision vector u in [-1, 1]^d  ->  physical levers.  u = 0 is the unmodified policy.
LEVERS = {
    "motion": [("state_open", 2, 0.10), ("state_closed", 2, 0.10), ("bias_open", 2, 0.25), ("bias_closed", 2, 0.25)],
    "noise": [("noise_z", 8, 3.0)],
    "motion_noise": [("state_open", 2, 0.10), ("state_closed", 2, 0.10), ("bias_open", 2, 0.25),
                     ("bias_closed", 2, 0.25), ("noise_z", 6, 3.0)],
}


def lever_dim(name):
    return sum(n for _, n, _ in LEVERS[name])


def decode(name, u):
    u = np.clip(np.asarray(u, dtype=np.float64), -1, 1)
    out, i = {}, 0
    for block, n, scale in LEVERS[name]:
        v = u[i:i + n] * scale
        i += n
        if block.startswith("state") or block.startswith("bias"):
            v = np.r_[v, 0.0]  # xy only; height unchanged
        out[block] = v
    return out


_RESIDUAL = {}


def residual_memory(path="memory/rbf-v1"):
    """The earlier demonstration-residual RBF memory, unchanged, as a comparison arm."""
    if path not in _RESIDUAL:
        from rbf_memory import RBFMemory
        _RESIDUAL[path] = RBFMemory(path, "rbf")
    return _RESIDUAL[path]


def probe_features(pool, client, jobs, seed=7):
    """Policy vision features of each job's starting observation (decided before acting).

    The projector features depend on the two camera images only, so they equal the
    features the episode itself produces at its first query.
    """
    batch_size = len(pool.connections)
    out = [None] * len(jobs)
    index = {id(j): n for n, j in enumerate(jobs)}
    for offset in range(0, len(jobs), batch_size):
        group = pool.arrange(jobs[offset:offset + batch_size])
        prepared = pool.call("prepare", {i: (j, seed) for i, j in enumerate(group)})
        fill = 0
        batch = {k: np.stack([prepared[i if i < len(group) else fill]["observation"][k] for i in range(batch_size)])
                 for k in ["image", "wrist_image", "state"]}
        prompts = [prepared[i if i < len(group) else fill]["instruction"] for i in range(batch_size)]
        seeds = [query_seed(seed, group[i if i < len(group) else fill], 0) for i in range(batch_size)]
        noise = np.stack([np.random.default_rng(s).standard_normal((50, 32)).astype(np.float32) for s in seeds])
        pred = client.infer(batch, prompts, seeds, noise)
        for i in range(len(group)):
            out[index[id(group[i])]] = {"features": pred["features"][i], "state": prepared[i]["observation"]["state"],
                                        "instruction": prepared[i]["instruction"], "task": prepared[i]["task"],
                                        "initial_observation_sha256": prepared[i]["initial_observation_sha256"]}
    return out


def warped_state(state, decision, closed):
    state = np.asarray(state, dtype=np.float32).copy()
    shift = decision.get("state_closed" if closed else "state_open")
    if shift is not None:
        state[:3] += np.asarray(shift, dtype=np.float32)
    return state


def run_episodes(pool, client, jobs, seed=7, log=None, keep_frames=False, replan=10):
    """jobs: list of dicts with suite/task_id/episode/attempt/decision. Returns one record per job."""
    batch_size = len(pool.connections)
    records = []
    for offset in range(0, len(jobs), batch_size):
        group = pool.arrange(jobs[offset:offset + batch_size])
        started = time.perf_counter()
        prepared = pool.call("prepare", {i: (j, seed) for i, j in enumerate(group)})
        observed = {i: r["observation"] for i, r in prepared.items()}
        closed = {i: False for i in prepared}
        success = {i: False for i in prepared}
        steps = {i: 0 for i in prepared}
        first_features, first_state = {}, {}
        eef_path = {i: [observed[i]["state"][:3].tolist()] for i in prepared}
        grip_events = {i: [] for i in prepared}
        frames = {i: [] for i in prepared}
        limit = {i: max_steps(j["suite"]) for i, j in enumerate(group)}
        for query_index, step in enumerate(range(0, max(limit.values()), replan)):
            active = [i for i in prepared if not success[i] and step < limit[i]]
            if not active:
                break
            fill = active[0]
            batch = {"image": np.stack([observed[i if i in active else fill]["image"] for i in range(batch_size)]),
                     "wrist_image": np.stack([observed[i if i in active else fill]["wrist_image"] for i in range(batch_size)]),
                     "state": np.stack([warped_state(observed[i if i in active else fill]["state"],
                                                     group[i if i in active else fill]["decision"],
                                                     closed[i if i in active else fill]) for i in range(batch_size)])}
            prompts = [prepared[i if i in active else fill]["instruction"] for i in range(batch_size)]
            seeds = [query_seed(seed, group[i], step) if i in active else 0 for i in range(batch_size)]
            noise = None
            if any("noise_z" in group[i]["decision"] for i in active):
                # Base noise is drawn on the client from the same per-query seed for every method,
                # so z = 0 reproduces the unsteered sample exactly within this runner.
                base = [np.random.default_rng(seeds[i]).standard_normal((50, 32)).astype(np.float32)
                        for i in range(batch_size)]
                noise = np.stack([noise_from_z(group[i]["decision"]["noise_z"], query_index, base[i])
                                  if i in active and "noise_z" in group[i]["decision"] else base[i]
                                  for i in range(batch_size)])
            elif any(group[i]["decision"].get("client_noise") for i in active):
                noise = np.stack([np.random.default_rng(seeds[i]).standard_normal((50, 32)).astype(np.float32)
                                  for i in range(batch_size)])
            pred = client.infer(batch, prompts, seeds, noise)
            chunks = {}
            for i in active:
                chunk = pred["actions"][i].copy()
                decision = group[i]["decision"]
                bias = decision.get("bias_closed" if closed[i] else "bias_open", decision.get("bias"))
                if bias is not None:
                    chunk[:, :3] = np.clip(chunk[:, :3] + np.asarray(bias, dtype=np.float32), -1, 1)
                if decision.get("residual"):
                    chunk, _ = residual_memory().apply(chunk, pred["features"][i], observed[i]["state"], prompts[i])
                chunks[i] = chunk
                if i not in first_features:
                    first_features[i] = pred["features"][i]
                    first_state[i] = observed[i]["state"].copy()
            for tick in range(replan):
                moving = [i for i in active if not success[i] and step + tick < limit[i]]
                if not moving:
                    break
                results = pool.call("step", {i: chunks[i][tick] for i in moving})
                for i, result in results.items():
                    action = chunks[i][tick]
                    now_closed = bool(action[6] > 0)
                    if now_closed != closed[i]:
                        grip_events[i].append([steps[i], int(now_closed)])
                    closed[i] = now_closed
                    observed[i] = result["observation"]
                    success[i] = result["success"]
                    steps[i] += 1
                    if keep_frames and group[i].get("video"):
                        frames[i].append(np.concatenate([observed[i]["image"], observed[i]["wrist_image"]], axis=1))
            for i in active:
                eef_path[i].append(observed[i]["state"][:3].tolist())
        final = pool.call("progress", {i: None for i in prepared})
        for i, job in enumerate(group):
            goal = final[i]["goal"]
            distances = [g["xy_distance"] for g in goal if g["xy_distance"] is not None and not g["satisfied"]]
            satisfied = float(np.mean([g["satisfied"] for g in goal])) if goal else float(success[i])
            record = {**{k: v for k, v in job.items() if k not in {"decision", "video"}},
                      "decision": {k: np.asarray(v).tolist() for k, v in job["decision"].items()},
                      "task": prepared[i]["task"], "instruction": prepared[i]["instruction"],
                      "success": bool(success[i]), "steps": steps[i],
                      "goal": goal, "goal_fraction": satisfied,
                      "min_unsatisfied_xy_distance": float(min(distances)) if distances else 0.0,
                      "initial_objects": prepared[i]["objects"], "final_objects": final[i]["objects"],
                      "initial_state_sha256": prepared[i]["initial_state_sha256"],
                      "initial_observation_sha256": prepared[i]["initial_observation_sha256"],
                      "n_init_states": prepared[i]["n_init_states"],
                      "eef_path": eef_path[i], "grip_events": grip_events[i],
                      "first_state": first_state[i].tolist(),
                      "seconds_in_batch": time.perf_counter() - started}
            record["first_features"] = first_features[i]
            if keep_frames and frames[i]:
                record["frames"] = frames[i]
            records.append(record)
            if log is not None:
                log({k: v for k, v in record.items() if k not in {"first_features", "frames", "eef_path", "goal",
                                                                    "initial_objects", "final_objects"}})
    return records


def outcome_score(record):
    """Success first; partial credit from goal predicates and closeness (label only)."""
    if record["success"]:
        return 1.0
    closeness = float(np.exp(-record["min_unsatisfied_xy_distance"] / 0.08))
    return 0.5 * record["goal_fraction"] + 0.3 * closeness * (1 - record["goal_fraction"])
