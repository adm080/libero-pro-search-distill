"""How different are a task's starting scenes? Official initial states vs fresh samples.

Reads object poses (no rendering, CPU only) for the official LIBERO-PRO initial states of
one task and for fresh layouts drawn by the task's own placement sampler (env.reset(),
the sampler the official states come from). Experiment 2 can then add new scenes from
the same distribution while the official test scenes stay untouched. Optionally relates
plain pi0.5's outcomes per official scene to the layout.
"""
import argparse
import contextlib
import io
import json
from pathlib import Path

import numpy as np

from steer_sim import activate

ROOT = Path(__file__).resolve().parent


def poses(env):
    inner = env.env
    out = {}
    for name, body in inner.obj_body_id.items():
        x, y, z = inner.sim.data.body_xpos[body]
        w, qx, qy, qz = inner.sim.data.body_xquat[body]
        out[name] = (float(x), float(y), float(np.arctan2(2 * (w * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))))
    return out


def summarize(layouts):
    rows = {}
    for name in layouts[0]:
        a = np.array([l[name] for l in layouts])
        yaw = np.unwrap(a[:, 2])
        rows[name] = {"x_range_cm": round(100 * float(np.ptp(a[:, 0])), 2), "y_range_cm": round(100 * float(np.ptp(a[:, 1])), 2),
                      "yaw_range_deg": round(float(np.degrees(np.ptp(yaw))), 1)}
    return rows


def main(a):
    activate("libero_pro")
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs.env_wrapper import ControlEnv
    with contextlib.redirect_stdout(io.StringIO()):
        suite = benchmark.get_benchmark_dict()[a.suite]()
    task = suite.get_task(a.task)
    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = ControlEnv(bddl_file_name=bddl.as_posix(), use_camera_obs=False, has_renderer=False,
                     has_offscreen_renderer=False)
    official = []
    for state in suite.get_task_init_states(a.task):
        env.reset()
        env.set_init_state(state)
        official.append(poses(env))
    sampled = []
    for k in range(a.samples):
        env.seed(a.sample_seed + k)
        env.reset()
        sampled.append(poses(env))
    env.close()

    result = {"task": task.name, "official": summarize(official), "sampled": summarize(sampled),
              "official_poses": official, "sampled_poses": sampled}
    print(f"{task.name}: per-object spread (x cm, y cm, yaw deg)")
    print(f"{'object':34s} {'official 50':>22s} {'fresh samples':>22s}")
    for name in result["official"]:
        o, s = result["official"][name], result["sampled"][name]
        print(f"{name:34s} {o['x_range_cm']:6.2f} {o['y_range_cm']:6.2f} {o['yaw_range_deg']:7.1f}"
              f"   {s['x_range_cm']:6.2f} {s['y_range_cm']:6.2f} {s['yaw_range_deg']:7.1f}")

    if a.outcomes:
        rows = [json.loads(l) for l in (ROOT / a.outcomes / "episodes.jsonl").read_text().splitlines()]
        win = {r["episode"]: r["success"] for r in rows if r["suite"] == a.suite and r["task_id"] == a.task}
        ok = np.array([win[i] for i in range(len(official))], dtype=bool)
        print(f"\nplain pi0.5 in {a.outcomes}: {ok.sum()}/{len(ok)}; mean pose of successes vs failures (cm, deg)")
        for name in official[0]:
            p = np.array([o[name] for o in official])
            d = 100 * (p[ok, :2].mean(0) - p[~ok, :2].mean(0))
            print(f"  {name:32s} dx {d[0]:+5.2f}  dy {d[1]:+5.2f}  dyaw {np.degrees(p[ok, 2].mean() - p[~ok, 2].mean()):+6.1f}")
    out = ROOT / a.output
    out.write_text(json.dumps(result, indent=1))
    print(f"\nwrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--suite", default="libero_spatial_swap")
    p.add_argument("--task", type=int, default=1)
    p.add_argument("--samples", type=int, default=50)
    p.add_argument("--sample-seed", type=int, default=1000)
    p.add_argument("--outcomes", default="runs/pro-position-official")
    p.add_argument("--output", default="runs/scene-layouts-spatial1.json")
    main(p.parse_args())
