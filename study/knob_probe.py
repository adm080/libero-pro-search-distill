"""How does a knob act on the model? Action-level probe on each scene's first frame (no episodes, ~1 min per scene).

For the knob designs of knob_bench.py it asks pi0.5 (the server on --port) for the first action chunk of each scene
under many knob settings and reports, for the 5 actions that run before the next replan:
  - spread: RMS distance of the commanded 5-step hand displacement from its mean (cm; a +-1 command is 5 cm per step)
    and the share of gripper-close commands, over random knob settings, next to fresh-noise resampling (the same
    distribution for every K in expectation, since every fixed u gives exactly N(0, I) noise);
  - smoothness: how much that displacement changes when u moves by delta along a random direction, and how much the
    noise itself moves (RMS per entry); a surrogate can only model a landscape whose small steps make small changes;
  - temperature: spread, shift of the mean displacement from s = 1, and the share of commands the controller clips
    (|a| > 1), for s from 0.25 to 2.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from long_dycors import BASIS_SEED
from scene_dycors import FRESH_BASE, base_noise
from steer_episodes import PolicyClient, noise_from_z
from steer_sim import SimulationPool, activate

ROOT = Path(__file__).resolve().parent
STEP_CM = 5.0  # OSC_POSE output_max: a +-1 translation command asks for 5 cm per control step
DELTAS = (0.01, 0.03, 0.1, 0.3, 1.0)
SCALES = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)


def displacement(actions):
    """(n, 50, 7) chunks -> (n, 3) commanded hand displacement over the 5 executed actions, in cm."""
    return STEP_CM * np.asarray(actions)[:, :5, :3].sum(axis=1)


def spread(actions):
    d = displacement(actions)
    return {"spread_cm": round(float(np.sqrt(((d - d.mean(0)) ** 2).sum(1).mean())), 2),
            "gripper_close_share": round(float((np.asarray(actions)[:, :5, 6] > 0).mean()), 3),
            "clipped_share": round(float((np.abs(np.asarray(actions)[:, :5, :6]) > 1).mean()), 4)}


class Querier:
    def __init__(self, client, obs, prompt, batch=8):
        self.client, self.prompt, self.batch = client, prompt, batch
        self.obs = {k: np.stack([obs[k]] * batch) for k in ["image", "wrist_image", "state"]}

    def __call__(self, noises):
        out = []
        for i in range(0, len(noises), self.batch):
            chunk = list(noises[i:i + self.batch])
            n = len(chunk)
            chunk += [chunk[-1]] * (self.batch - n)
            pred = self.client.infer(self.obs, [self.prompt] * self.batch, [0] * self.batch,
                                     np.stack(chunk).astype(np.float32))
            out.extend(pred["actions"][:n])
        return np.asarray(out)


def probe_scene(query, suite, task, scene, seed, rng, samples):
    base = base_noise(seed, suite, task, scene, 0)
    def mix(u, k):  # k directions: noise_from_z takes the basis size from len(u)
        assert len(u) == k
        return noise_from_z(3.0 * np.clip(u, -1, 1), 0, base, BASIS_SEED)
    fresh = [rng.standard_normal((50, 32)).astype(np.float32) for _ in range(samples)]
    res = {"resample": spread(query(fresh))}
    for k in (8, 16, 32):
        U = rng.uniform(-1, 1, (samples, k))
        res[f"dirs-{k}"] = spread(query([mix(u, k) for u in U]))
        smooth = []
        for delta in DELTAS:
            U0 = rng.uniform(-1, 1, (16, k))
            D = rng.standard_normal((16, k))
            D /= np.linalg.norm(D, axis=1, keepdims=True)
            a0 = query([mix(u, k) for u in U0])
            n0 = [mix(u, k) for u in U0]
            n1 = [mix(u + delta * d, k) for u, d in zip(U0, D)]
            a1 = query(n1)
            smooth.append({"delta_u": delta,
                           "noise_rms_change": round(float(np.mean([np.sqrt(((x - y) ** 2).mean()) for x, y in zip(n0, n1)])), 3),
                           "displacement_change_cm": round(float(np.linalg.norm(displacement(a1) - displacement(a0), axis=1).mean()), 2)})
        res[f"dirs-{k}"]["smoothness"] = smooth
    temp = []
    ref = displacement(query(fresh)).mean(0)
    for s in SCALES:
        acts = query([x * np.float32(s) for x in fresh])
        temp.append({"scale": s, **spread(acts),
                     "mean_shift_cm": round(float(np.linalg.norm(displacement(acts).mean(0) - ref)), 2)})
    res["temperature"] = temp
    return res


def main(a):
    activate("libero_pro")
    client = PolicyClient(a.port)
    pool = SimulationPool(1, "libero_pro")
    rng = np.random.default_rng(a.seed)
    results = {"policy": {k: client.metadata.get(k) for k in ("checkpoint", "expert_weights")}, "scenes": {}}
    try:
        for spec in a.scenes:
            suite, task, scene = spec.split(":")
            task, scene = int(task), int(scene)
            assert scene >= FRESH_BASE, f"{spec}: official benchmark scene"
            job = {"suite": suite, "task_id": task, "episode": scene, "attempt": 0,
                   "scene_file": str((ROOT / f"scenes/{suite}-{task}-fresh.npz").resolve()), "scene_index": scene - FRESH_BASE}
            prepared = pool.call("prepare", {0: (job, a.seed)})[0]
            query = Querier(client, prepared["observation"], prepared["instruction"])
            results["scenes"][spec] = probe_scene(query, suite, task, scene, a.seed, rng, a.samples)
            print(json.dumps({spec: results["scenes"][spec]}), flush=True)
    finally:
        pool.close()
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    (out / "probe.json").write_text(json.dumps(results, indent=1))
    lines = ["# Knob probe: what each knob does to pi0.5's first five actions", "",
             "| Scene | Knob | Spread of 5-step hand move (cm) | Gripper-close share | Clipped share |", "|---|---|---:|---:|---:|"]
    for spec, r in results["scenes"].items():
        for name in ["resample", "dirs-8", "dirs-16", "dirs-32"]:
            lines.append(f"| {spec} | {name} | {r[name]['spread_cm']} | {r[name]['gripper_close_share']} | {r[name]['clipped_share']} |")
    lines += ["", "Smoothness: change of the 5-step hand move when u moves by delta (cm), and the noise change (RMS per entry)", "",
              "| Scene | Knob | " + " | ".join(f"delta {d}" for d in DELTAS) + " |", "|---|---|" + "---:|" * len(DELTAS)]
    for spec, r in results["scenes"].items():
        for k in (8, 16, 32):
            cells = [f"{c['displacement_change_cm']} cm / {c['noise_rms_change']}" for c in r[f"dirs-{k}"]["smoothness"]]
            lines.append(f"| {spec} | dirs-{k} | " + " | ".join(cells) + " |")
    lines += ["", "Temperature (fresh noise scaled by s)", "",
              "| Scene | s | Spread (cm) | Mean shift from s = 1 (cm) | Gripper-close share | Clipped share |", "|---|---:|---:|---:|---:|---:|"]
    for spec, r in results["scenes"].items():
        for t in r["temperature"]:
            lines.append(f"| {spec} | {t['scale']} | {t['spread_cm']} | {t['mean_shift_cm']} | {t['gripper_close_share']} | {t['clipped_share']} |")
    (out / "probe.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "completion.json").write_text(json.dumps({"scenes": list(results["scenes"])}))
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scenes", nargs="+", required=True)
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--port", type=int, default=8780)
    p.add_argument("--output", required=True)
    main(p.parse_args())
