"""Simulator side of the steering study: LIBERO, LIBERO-PRO and LIBERO-Plus workers.

The original study's runtime files stay untouched (their hashes are recorded in
completed protocols). This module adds the LIBERO-PRO fork as a separate vendor
tree and exposes per-episode diagnostics (end-effector path, object positions)
that are used only as outcome labels, never as policy inputs or memory keys.
"""
import contextlib
import hashlib
import io
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import sys
import traceback

ROOT = Path(__file__).resolve().parent
BASE_SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
BASE_MAX_STEPS = dict(zip(BASE_SUITES, [220, 280, 300, 520]))
VENDORS = {"libero": "LIBERO", "libero_plus": "LIBERO-plus", "libero_pro": "LIBERO-PRO"}
_DLL_HANDLES = []


def base_suite(suite):
    for name in BASE_SUITES:
        if suite == name or suite.startswith(name + "_"):
            return name
    raise KeyError(suite)


def max_steps(suite):
    return BASE_MAX_STEPS[base_suite(suite)]


def activate(kind):
    vendor = ROOT / "vendor" / VENDORS[kind]
    config = ROOT / "runtime" / kind
    config.mkdir(parents=True, exist_ok=True)
    datasets = ROOT / "datasets"
    datasets.mkdir(exist_ok=True)
    base = vendor / "libero/libero"
    paths = {"benchmark_root": base, "bddl_files": base / "bddl_files",
             "init_states": base / "init_files", "assets": base / "assets", "datasets": datasets}
    (config / "config.yaml").write_text(json.dumps({k: v.as_posix() for k, v in paths.items()}, indent=2))
    os.environ["LIBERO_CONFIG_PATH"] = str(config)
    os.environ.setdefault("MUJOCO_GL", "glfw" if sys.platform == "win32" else "egl")
    sys.path.insert(0, str(vendor))
    if sys.platform == "win32":
        import importlib.util
        import shutil
        import mujoco
        rs = Path(importlib.util.find_spec("robosuite").submodule_search_locations[0])
        dll = rs / "utils/mujoco.dll"
        if not dll.exists():
            shutil.copy2(Path(mujoco.__file__).parent / "mujoco.dll", dll)
        spec = importlib.util.spec_from_file_location("robosuite.macros", rs / "macros.py")
        macros = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(macros)
        macros.MUJOCO_GPU_RENDERING = False
        macros.FILE_LOGGING_LEVEL = None
        sys.modules["robosuite.macros"] = macros
        if kind == "libero_plus":
            magick = ROOT / "runtime/imagemagick/Library/bin"
            for name in ["MagickWand-7.Q16HDRI-10.dll", "MagickCore-7.Q16HDRI-10.dll"]:
                alias = magick / ("lib" + name)
                if not alias.exists():
                    os.link(magick / name, alias)
            os.environ["MAGICK_HOME"] = str(magick)
            os.environ["WAND_MAGICK_LIBRARY_SUFFIX"] = "-7.Q16HDRI-10"
            os.environ["PATH"] = str(magick) + os.pathsep + os.environ["PATH"]
            _DLL_HANDLES.append(os.add_dll_directory(str(magick)))
    return vendor


def policy_observation(obs):
    import numpy as np
    quat = np.clip(np.asarray(obs["robot0_eef_quat"], dtype=float), -1, 1)
    den = np.sqrt(1 - quat[3] ** 2)
    rot = np.zeros(3) if np.isclose(den, 0) else quat[:3] * 2 * np.arccos(quat[3]) / den
    return {"image": np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]),
            "wrist_image": np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]),
            "state": np.r_[obs["robot0_eef_pos"], rot, obs["robot0_gripper_qpos"]].astype(np.float32)}


def observation_sha(obs):
    import numpy as np
    return hashlib.sha256(b"".join(np.ascontiguousarray(obs[k]).tobytes()
                                   for k in ["image", "wrist_image", "state"])).hexdigest()


class Slot:
    """One environment; hard reset per episode, isolated RNG stream per episode."""

    def __init__(self):
        self.env, self.key = None, None
        self.scene_files = {}

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None

    def prepare(self, suite, job, seed):
        import numpy as np
        from libero.libero import get_libero_path
        from libero.libero.envs import OffScreenRenderEnv
        key = job["suite"], job["task_id"]
        if key != self.key:
            self.close()
            np.random.seed(seed)
            random.seed(seed)
            self.task = suite.get_task(job["task_id"])
            bddl = Path(get_libero_path("bddl_files")) / self.task.problem_folder / self.task.bddl_file
            self.env = OffScreenRenderEnv(bddl_file_name=bddl.as_posix(), camera_heights=256, camera_widths=256)
            self.env.seed(seed)
            self.initial_states = suite.get_task_init_states(job["task_id"])
            self.key = key
            self.interest = list(getattr(self.env.env, "obj_of_interest", []) or [])
        self.env.seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        self.env.reset()
        if job.get("scene_file"):  # a fresh layout from make_fresh_scenes.py instead of an official state
            if job["scene_file"] not in self.scene_files:
                self.scene_files[job["scene_file"]] = np.load(job["scene_file"])["states"]
            self.initial = np.asarray(self.scene_files[job["scene_file"]][job["scene_index"]])
        else:
            self.initial = np.asarray(self.initial_states[job["episode"] % len(self.initial_states)])
        self.obs = self.env.set_init_state(self.initial)
        for _ in range(10):
            self.obs, _, _, _ = self.env.step([0.] * 6 + [-1.])
        self.np_state, self.py_state = np.random.get_state(), random.getstate()
        self.done = False
        self.initial_objects = self.object_positions()

    def object_positions(self):
        out = {}
        env = self.env.env
        for name in self.interest:
            try:
                body = env.obj_body_id[name]
                out[name] = [float(v) for v in env.sim.data.body_xpos[body]]
            except Exception:
                pass
        return out

    def bodies(self):
        """Every body in env.obj_body_id (objects and fixtures) and the end effector, world xyz.
        Outcome label only (ejection check), never a policy input."""
        env = self.env.env
        names = sorted(env.obj_body_id)
        return {"names": names, "pos": [[float(v) for v in env.sim.data.body_xpos[env.obj_body_id[n]]] for n in names],
                "eef": [float(v) for v in self.obs["robot0_eef_pos"]]}

    def step(self, action):
        import numpy as np
        np.random.set_state(self.np_state)
        random.setstate(self.py_state)
        self.obs, reward, self.done, _ = self.env.step(list(map(float, action)))
        self.np_state, self.py_state = np.random.get_state(), random.getstate()
        return reward

    def progress(self):
        """Goal-predicate satisfaction and object-to-target distances (labels only)."""
        import numpy as np
        env = self.env.env
        rows = []
        for state in env.parsed_problem.get("goal_state", []):
            try:
                satisfied = bool(env._eval_predicate(state))
            except Exception:
                satisfied = False
            distance = None
            if len(state) == 3:
                try:
                    a = env.object_states_dict[state[1]].get_geom_state()["pos"]
                    b = env.object_states_dict[state[2]].get_geom_state()["pos"]
                    distance = float(np.linalg.norm(np.asarray(a)[:2] - np.asarray(b)[:2]))
                except Exception:
                    distance = None
            rows.append({"predicate": list(map(str, state)), "satisfied": satisfied, "xy_distance": distance,
                         "joint_remaining": joint_remaining(env, state)})
        return rows


def joint_remaining(env, predicate):
    """How much of an open / close / turnon / turnoff predicate is still to do: 0 once the joint passes LIBERO's own
    threshold, 1 at the far end of the joint's range (a drawer fully shut for 'open', a door fully open for 'close'),
    linear in between; None for other predicates. The thresholds are the fixture's articulation ranges, the ones
    LIBERO's checks use. Label only (lets the search see how far a drawer, door or knob got)."""
    import numpy as np
    try:
        kind, name = str(predicate[0]).lower(), str(predicate[1])
        if kind not in ("open", "close", "turnon", "turnoff") or len(predicate) != 2:
            return None
        state = env.object_states_dict[name]
        if state.object_state_type == "site":
            joints, owner = env.object_sites_dict[name].joints, env.get_object(state.parent_name)
        else:
            joints, owner = env.get_object(name).joints, env.get_object(name)
        art = owner.object_properties["articulation"]
        on, off = ((art["default_open_ranges"], art["default_close_ranges"]) if kind in ("open", "close") else
                   (art["default_turnon_ranges"], art["default_turnoff_ranges"]))
        above = min(on) > max(off)
        t_on, t_off = (min(on), max(off)) if above else (max(on), min(off))  # the threshold ends facing each other
        rem = []
        for j in joints:
            q = float(env.sim.data.qpos[env.sim.model.get_joint_qpos_addr(j)])
            lo, hi = map(float, env.sim.model.jnt_range[env.sim.model.joint_name2id(j)])
            far_on, far_off = ((hi, lo) if above else (lo, hi)) if hi > lo else (t_on, t_off)
            if kind in ("open", "turnon"):
                rem.append((t_on - q) / (t_on - far_off) if t_on != far_off else float(q < t_on))
            else:
                rem.append((q - t_off) / (far_on - t_off) if far_on != t_off else float(q > t_off))
        if not rem:
            return None
        # open / turn on: one joint past the threshold is enough; close / turn off: every joint must be back
        return float(np.clip(min(rem) if kind in ("open", "turnon") else max(rem), 0, 1))
    except Exception:
        return None


def worker(connection, kind):
    activate(kind)
    from libero.libero import benchmark
    slot, suites = Slot(), {}
    try:
        while True:
            command, value = connection.recv()
            if command == "prepare":
                job, seed = value
                if job["suite"] not in suites:
                    with contextlib.redirect_stdout(io.StringIO()):
                        suites[job["suite"]] = benchmark.get_benchmark_dict()[job["suite"]]()
                slot.prepare(suites[job["suite"]], job, seed)
                obs = policy_observation(slot.obs)
                bddl_language = str(getattr(slot.env, "language_instruction", "") or "").strip().strip('"')
                instruction = bddl_language if job.get("instruction_source") == "bddl" and bddl_language else slot.task.language
                connection.send(("ok", {"observation": obs, "task": slot.task.name,
                                         "instruction": instruction, "registry_instruction": slot.task.language,
                                         "bddl_instruction": bddl_language,
                                         "initial_state_sha256": hashlib.sha256(slot.initial.tobytes()).hexdigest(),
                                         "initial_observation_sha256": observation_sha(obs),
                                         "objects": slot.initial_objects, "bodies": slot.bodies(),
                                         "n_init_states": len(slot.initial_states)}))
            elif command == "step":
                reward = slot.step(value)
                connection.send(("ok", {"observation": policy_observation(slot.obs),
                                         "success": bool(slot.done), "reward": float(reward),
                                         "bodies": slot.bodies()}))
            elif command == "objects":
                connection.send(("ok", slot.object_positions()))
            elif command == "progress":
                connection.send(("ok", {"goal": slot.progress(), "objects": slot.object_positions()}))
            elif command == "close":
                slot.close()
                connection.send(("ok", None))
                break
            else:
                raise ValueError(command)
    except BaseException:
        try:
            connection.send(("error", traceback.format_exc()))
        except Exception:
            pass
    finally:
        slot.close()
        connection.close()


class SimulationPool:
    def __init__(self, count, kind):
        self.kind = kind
        self.connections, self.processes = [], []
        ctx = mp.get_context("spawn")
        for _ in range(count):
            parent, child = ctx.Pipe()
            process = ctx.Process(target=worker, args=(child, kind), daemon=True)
            process.start()
            child.close()
            self.connections.append(parent)
            self.processes.append(process)

    def arrange(self, jobs):
        """Order a batch so each worker keeps the task it already has loaded when possible."""
        keys = getattr(self, "keys", [None] * len(self.connections))
        slots = [None] * len(self.connections)
        rest = []
        for job in jobs:
            k = (job["suite"], job["task_id"])
            free = [i for i, key in enumerate(keys) if key == k and slots[i] is None]
            if free:
                slots[free[0]] = job
            else:
                rest.append(job)
        for job in rest:
            slots[slots.index(None)] = job
        ordered = [j for j in slots if j is not None]
        return ordered

    def call(self, command, values, timeout=300):
        if command == "prepare":
            if not hasattr(self, "keys"):
                self.keys = [None] * len(self.connections)
            for i, (job, _) in values.items():
                self.keys[i] = (job["suite"], job["task_id"])
        for i, value in values.items():
            self.connections[i].send((command, value))
        results = {}
        for i in values:
            if not self.connections[i].poll(timeout):
                raise TimeoutError(f"Simulator worker {i} timed out during {command}")
            status, result = self.connections[i].recv()
            if status != "ok":
                raise RuntimeError(f"Simulator worker {i}: {result}")
            results[i] = result
        return results

    def close(self):
        for connection, process in zip(self.connections, self.processes):
            if process.is_alive():
                try:
                    connection.send(("close", None))
                except (OSError, EOFError):
                    pass
        for connection, process in zip(self.connections, self.processes):
            process.join(timeout=20)
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
            connection.close()
