"""Where does LIBERO's sampler put an object that starts on a fixture (e.g. Spatial 3's second bowl, 'On
akita_black_bowl_2 wooden_cabinet_1_top_side'), relative to where the fixture actually is after the reset?

For each task given, a few seeded resets as make_fresh_scenes.py does them, then: the fixture body, the target
site, the object, whether each init predicate of the task file holds, and the same after 10 physics steps.
No policy; layouts are not saved.

  .venv-sim/Scripts/python.exe fixture_placement_check.py libero_spatial_swap:3 libero_spatial_swap:9
"""
import contextlib
import io
import sys
from pathlib import Path

import numpy as np

from steer_sim import activate


def report(inner, label):
    names = sorted(inner.obj_body_id)
    pos = {n: np.round(inner.sim.data.body_xpos[inner.obj_body_id[n]], 3).tolist() for n in names}
    rows = []
    for pred in inner.parsed_problem["initial_state"]:
        try:
            ok = bool(inner._eval_predicate(pred))
        except Exception as exc:
            ok = f"error {exc!r}"[:60]
        rows.append((" ".join(pred), ok))
    print(f"  {label}: " + "; ".join(f"{n} {pos[n]}" for n in names if "bowl" in n or "cabinet" in n or "plate" in n))
    print("     init predicates: " + "; ".join(f"{p}={ok}" for p, ok in rows))
    return all(ok is True for _, ok in rows)


def main(specs):
    activate("libero_pro")
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs.env_wrapper import ControlEnv
    for spec in specs:
        suite_name, t = spec.split(":")
        with contextlib.redirect_stdout(io.StringIO()):
            suite = benchmark.get_benchmark_dict()[suite_name]()
        task = suite.get_task(int(t))
        bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        env = ControlEnv(bddl_file_name=bddl.as_posix(), use_camera_obs=False, has_renderer=False,
                         has_offscreen_renderer=False)
        print(f"\n{spec}: {task.language}")
        env.reset()
        env.env.hard_reset = False
        inner = env.env
        for k in range(3):
            env.seed(20261021 + k)
            env.reset()
            report(inner, f"layout {k} after reset")
            for _ in range(10):
                env.step([0.0] * 6 + [-1.0])
            report(inner, f"layout {k} after 10 steps")
        # two passes: the second reset samples on-fixture objects against the fixture placed by the first
        for k in range(3):
            env.seed(20261021 + k)
            env.reset()
            inner._reset_internal()
            inner.sim.forward()
            report(inner, f"layout {k} two-pass")
            for _ in range(10):
                env.step([0.0] * 6 + [-1.0])
            report(inner, f"layout {k} two-pass after 10 steps")
        env.close()


if __name__ == "__main__":
    main(sys.argv[1:])
