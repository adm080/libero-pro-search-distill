"""Experiment 2: fresh starting scenes for one task, from the task's own placement sampler.

The official LIBERO-PRO initial states are draws from each task's BDDL placement regions
(libero_spatial_swap task 1: every object jitters inside a ~3 cm box, no rotation except
the cabinet's ~3 degrees; see scene_layouts.py). This draws more layouts from the same
sampler (env.reset() under one seed per layout), stores the flattened MuJoCo states for
scene_dycors.py --scene-file, and checks that each state reloads to the same poses.
The official scenes, including the test scenes 30-49, are left untouched.

--fix-fixture-sites (2026-10-23): LIBERO's reset samples objects that start on a fixture site before it moves the
fixture into its region. For the 5 Spatial tasks whose fixtures LIBERO-PRO moved (3, 4, 6, 7, 9) this left the second
bowl or the plate ~1 m in the air where the cabinet / stove used to be, which is why those tasks were never searched.
With the flag such objects are put on the site where the fixture now is, and a layout is kept only if the task
file's own init predicates for them hold after settling, also under the episode's seeded fixture placement.
"""
import argparse
import contextlib
import io
import json
from pathlib import Path

import numpy as np

from scene_layouts import poses
from steer_sim import activate

ROOT = Path(__file__).resolve().parent


def heights(env):
    inner = env.env
    return {name: float(inner.sim.data.body_xpos[body][2]) for name, body in inner.obj_body_id.items()}


def gap(p, q, skip=()):
    """Largest movable-object displacement (m) between two layouts."""
    return max(float(np.hypot(p[n][0] - q[n][0], p[n][1] - q[n][1])) for n in p if n not in skip)


def on_fixture_site_predicates(inner):
    """Init predicates '(On obj <fixture site>)' / '(In obj <fixture site>)' of the task file."""
    out = []
    for pred in inner.parsed_problem["initial_state"]:
        if len(pred) == 3 and pred[0].lower() in ("on", "in") and pred[1] in inner.objects_dict \
                and pred[2] in inner.object_sites_dict:
            parent = getattr(inner.object_states_dict.get(pred[2]), "parent_name", None)
            if parent in inner.fixtures_dict:
                out.append(pred)
    return out


def place_on_fixture_sites(env, preds, rng, settle=40):
    """LIBERO samples an object that starts on a fixture site (e.g. Spatial 3's '(On akita_black_bowl_2
    wooden_cabinet_1_top_side)') before it moves the fixture into its region; on the tasks whose fixtures
    LIBERO-PRO moved (Spatial 3, 4, 6, 7, 9) such objects appear ~1 m up where the fixture used to be and fall.
    Re-place each on its site where the fixture now is (random offset within 1.5 cm of the site centre), let it
    settle, and return whether those predicates and the object-on-object ones hold. Uses the task file only."""
    inner = env.env
    inner.sim.forward()
    for _, obj, site in preds:
        pos = np.array(inner.sim.data.get_site_xpos(site), dtype=float)
        joint = inner.objects_dict[obj].joints[-1]
        q = np.array(inner.sim.data.get_joint_qpos(joint), dtype=float)
        q[:3] = [pos[0] + rng.uniform(-0.015, 0.015), pos[1] + rng.uniform(-0.015, 0.015), pos[2] + 0.02]
        inner.sim.data.set_joint_qpos(joint, q)
        inner.sim.data.set_joint_qvel(joint, np.zeros(6))
    inner.sim.forward()
    for _ in range(settle):
        env.step([0.0] * 6 + [-1.0])
    checks = preds + [p for p in inner.parsed_problem["initial_state"]
                      if len(p) == 3 and p[1] in inner.objects_dict and p[2] in inner.objects_dict]
    return all(bool(inner._eval_predicate(p)) for p in checks)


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
    official = suite.get_task_init_states(a.task)
    env.reset()
    # Later resets only resample the placements (LIBERO's _reset_internal draws them on every
    # reset); rebuilding the MuJoCo model each time (hard reset) takes ~1 s and changes nothing.
    env.env.hard_reset = False
    off_poses, off_z = [], []
    for state in official:
        env.set_init_state(state)
        off_poses.append(poses(env))
        off_z.append(heights(env))
    states, fresh_poses, fresh_z = [], [], []
    site_preds = on_fixture_site_predicates(env.env) if a.fix_fixture_sites else []
    seeds, rejected = [], 0
    k = 0
    while len(states) < a.count:
        env.seed(a.seed + k)
        env.reset()
        ok = not site_preds or place_on_fixture_sites(env, site_preds, np.random.default_rng(a.seed + k))
        state, p, z = env.get_sim_state().copy(), poses(env), heights(env)
        if ok and site_preds:
            # at episode start the fixtures come from the run's own seeded reset (a few cm / degrees away), so the
            # layout must also hold there: reload it the way steer_sim.Slot.prepare does and check again
            env.seed(a.episode_seed)
            env.reset()
            env.set_init_state(state)
            for _ in range(10):
                env.step([0.0] * 6 + [-1.0])
            ok = all(bool(env.env._eval_predicate(pred)) for pred in site_preds)
        if not ok:
            rejected += 1  # an object did not come to rest where the task file puts it; draw the next seed
            k += 1
            assert rejected <= 3 * a.count, "most layouts fail their init predicates"
            continue
        states.append(state)
        fresh_poses.append(p)
        fresh_z.append(z)
        seeds.append(a.seed + k)
        k += 1
    states = np.stack(states)
    assert states.shape[1] == np.asarray(official[0]).shape[0], "state size differs from the official states"
    # Fixtures (cabinet, stove) are placed by editing the model on every reset, not stored in
    # the state; at episode start they come from the seeded reset, as for official scenes.
    fixtures = set(env.env.fixtures_dict)
    reload_error = 0.0
    for state, p in zip(states, fresh_poses):
        env.set_init_state(state)
        q = poses(env)
        reload_error = max(reload_error, max(abs(q[n][i] - p[n][i]) for n in p if n not in fixtures for i in range(3)))
    env.close()

    nearest = [min(gap(p, q, fixtures) for q in off_poses) for p in fresh_poses]
    nearest_test = [min(gap(p, q, fixtures) for q in off_poses[30:]) for p in fresh_poses]
    official_nn = [min(gap(p, q, fixtures) for j, q in enumerate(off_poses) if j != i) for i, p in enumerate(off_poses)]
    dz = {n: round(100 * (np.mean([z[n] for z in fresh_z]) - np.mean([z[n] for z in off_z])), 2)
          for n in off_z[0] if n not in fixtures}
    out = ROOT / a.output
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, states=states, seeds=np.asarray(seeds))
    meta = {"suite": a.suite, "task": a.task, "task_name": task.name, "count": a.count, "seed": a.seed,
            "fixture_site_objects_replaced": [" ".join(p) for p in site_preds], "rejected_seeds": rejected,
            "state_size": int(states.shape[1]), "movable_reload_max_error": reload_error,
            "fixtures_not_in_state": sorted(fixtures),
            "fresh_to_nearest_official_cm": {"median": round(100 * float(np.median(nearest)), 2),
                                            "min": round(100 * float(np.min(nearest)), 2)},
            "fresh_to_nearest_test_scene_30_49_cm": {"median": round(100 * float(np.median(nearest_test)), 2),
                                                     "min": round(100 * float(np.min(nearest_test)), 2)},
            "official_to_nearest_other_official_cm": {"median": round(100 * float(np.median(official_nn)), 2),
                                                      "min": round(100 * float(np.min(official_nn)), 2)},
            "mean_height_fresh_minus_official_cm": dz}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--suite", default="libero_spatial_swap")
    p.add_argument("--task", type=int, default=1)
    p.add_argument("--count", type=int, default=400)
    p.add_argument("--seed", type=int, default=20261020)
    p.add_argument("--output", default="scenes/libero_spatial_swap-1-fresh.npz")
    p.add_argument("--fix-fixture-sites", action="store_true",
                   help="re-place objects that start on a fixture site where the fixture actually is (Spatial 3, 4, 6, 7, 9)")
    p.add_argument("--episode-seed", type=int, default=7, help="the searches' --seed (fixture placement at episode start)")
    main(p.parse_args())
