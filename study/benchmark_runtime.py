"""Platform setup and observation adapter for unmodified upstream LIBERO."""
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
# Standard OpenVLA/OpenPI evaluation limits, excluding the 10 settling steps.
MAX_STEPS = dict(zip(SUITES, [220, 280, 300, 520]))
_DLL_HANDLES = []


def activate_benchmark(kind="libero"):
    vendor = ROOT / "vendor" / {"libero": "LIBERO", "libero_plus": "LIBERO-plus"}[kind]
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
        # Robosuite 1.4 hard-codes a DLL location and forces Linux EGL on Windows.
        # Keep its physics / controller defaults; use native GLFW rendering.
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
        macros.MUJOCO_GPU_RENDERING = False  # Disable forced EGL, not GPU OpenGL.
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
    # Both upstream model evaluations rotate both views by 180 degrees.
    return {"image": np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]),
            "wrist_image": np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]),
            "state": np.r_[obs["robot0_eef_pos"], rot, obs["robot0_gripper_qpos"]].astype(np.float32)}


def create_env(suite, task_id, seed=7):
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    task = suite.get_task(task_id)
    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(bddl_file_name=bddl.as_posix(), camera_heights=256, camera_widths=256)
    env.seed(seed)
    return env, task
