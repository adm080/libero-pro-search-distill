"""Writes runs/task-goals.json: each LIBERO-PRO Position task's instruction, goal predicates (from its BDDL file),
objects of interest and body names. Labels for failure analysis only; nothing here is a policy input.
Run with .venv-sim (needs LIBERO-PRO); no rendering."""
import contextlib
import io
import json
from pathlib import Path

from steer_sim import activate

ROOT = Path(__file__).resolve().parent
SUITES = ["libero_spatial_swap", "libero_object_swap", "libero_goal_swap", "libero_10_swap"]


def main():
    activate("libero_pro")
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs.env_wrapper import ControlEnv
    out = {}
    for suite_name in SUITES:
        with contextlib.redirect_stdout(io.StringIO()):
            suite = benchmark.get_benchmark_dict()[suite_name]()
        for t in range(10):
            task = suite.get_task(t)
            bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
            with contextlib.redirect_stdout(io.StringIO()):
                env = ControlEnv(bddl_file_name=bddl.as_posix(), use_camera_obs=False, has_renderer=False,
                                 has_offscreen_renderer=False)
            inner = env.env
            out[f"{suite_name}:{t}"] = {"language": task.language, "goal": [list(map(str, g)) for g in inner.parsed_problem.get("goal_state", [])],
                                        "interest": list(getattr(inner, "obj_of_interest", []) or []),
                                        "bodies": sorted(inner.obj_body_id)}
            env.close()
    (ROOT / "runs/task-goals.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(k, v["goal"])


if __name__ == "__main__":
    main()
