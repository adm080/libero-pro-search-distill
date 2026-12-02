"""Simulator pool that can save and restore an episode's exact state, for branching searches.

An episode-level search replays every try from the start, so on a hard scene each try re-simulates an approach that
was often fine, and one shared knob code has to steer every replan at once. Branching instead saves the state at a
replan, then continues from it with several different noises in parallel (one per simulator): the shared prefix is
simulated once and each branch re-samples only what comes after it.

State = the MuJoCo state vector (qpos, qvel, ...), the solver's warm start (data.qacc_warmstart: MuJoCo seeds each
contact solve with the previous one, so without it two restored copies drift apart) and the actuator controls; the
robosuite observables' sampling timers, flags and last observed values (each observable samples on its own timer,
and its phase at a step boundary drifts with float rounding over the episode, so after a restore the arm could be
observed one 2 ms substep earlier or later); the environment clock; the robot's, controller's and gripper's numeric
attributes (the Panda gripper's speed-limited current_action, the controller's cached kinematics) and recent-value
buffers; the per-slot NumPy / random streams and the done flag. Fixtures are placed by editing the model at reset,
so every worker that restores a snapshot must have prepared the same job with the same seed (same model); prepare()
is the same call steer_sim uses. test_branch_sim.py checks that a restored continuation is bit-identical to the one
that never restored, on another worker too. One exception, PC2 only: the first camera frame rendered after a restore
can differ by +-1 in a few pixels (3 wrist-image values seen); the policy never sees it (it is queried at the restore
point, from the restored observation, and next 5 steps later), and all physics stay bit-identical.
"""
import copy
import multiprocessing as mp
import traceback

import numpy as np

import steer_sim
from steer_sim import Slot, policy_observation


NUMERIC = (np.ndarray, float, int, bool, np.floating, np.integer)


def numeric_vars(obj):
    return {k: copy.deepcopy(v) for k, v in vars(obj).items() if isinstance(v, NUMERIC)}


def snapshot(slot):
    env = slot.env.env
    data = env.sim.data
    return {"sim": np.asarray(slot.env.get_sim_state(), dtype=np.float64).copy(),
            "warmstart": np.array(data.qacc_warmstart, dtype=np.float64), "ctrl": np.array(data.ctrl, dtype=np.float64),
            # robosuite samples each observable on its own timer; its phase at a step boundary drifts with float
            # rounding over the episode, so a restore must bring the timers and the last observed values back too
            "observables": {n: (o._time_since_last_sample, o._sampled, o._current_delay,
                                copy.deepcopy(o._current_observed_value)) for n, o in env._observables.items()},
            "obs_cache": copy.deepcopy(env._obs_cache), "clock": (env.cur_time, env.timestep),
            "robots": [{"robot": numeric_vars(r), "controller": numeric_vars(r.controller), "gripper": numeric_vars(r.gripper),
                        "buffers": {k: copy.deepcopy(vars(v)) for k, v in vars(r).items() if hasattr(v, "buf")}}
                       for r in env.robots],
            "np_state": slot.np_state, "py_state": slot.py_state, "done": bool(slot.done)}


def restore(slot, snap):
    env = slot.env.env
    slot.env.set_init_state(snap["sim"])  # sets qpos / qvel and runs mj_forward
    data = env.sim.data
    data.qacc_warmstart[:] = snap["warmstart"]
    data.ctrl[:] = snap["ctrl"]
    for n, (t, sampled, delay, value) in snap["observables"].items():
        o = env._observables[n]
        o._time_since_last_sample, o._sampled, o._current_delay = t, sampled, delay
        o._current_observed_value = copy.deepcopy(value)
    env._obs_cache = copy.deepcopy(snap["obs_cache"])
    env.cur_time, env.timestep = snap["clock"]
    for robot, saved in zip(env.robots, snap["robots"]):
        vars(robot).update(copy.deepcopy(saved["robot"]))
        vars(robot.controller).update(copy.deepcopy(saved["controller"]))
        vars(robot.gripper).update(copy.deepcopy(saved["gripper"]))
        for k, state in saved["buffers"].items():
            vars(getattr(robot, k)).update(copy.deepcopy(state))
    slot.obs = env._get_observations()  # the observables' saved values: the observation the snapshot's step returned
    slot.np_state, slot.py_state, slot.done = snap["np_state"], snap["py_state"], snap["done"]


def worker(connection, kind):
    steer_sim.activate(kind)
    import contextlib
    import io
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
                connection.send(("ok", {"observation": policy_observation(slot.obs), "instruction": slot.task.language,
                                         "bodies": slot.bodies()}))
            elif command == "step":
                reward = slot.step(value)
                connection.send(("ok", {"observation": policy_observation(slot.obs), "success": bool(slot.done),
                                         "reward": float(reward), "bodies": slot.bodies()}))
            elif command == "snapshot":
                connection.send(("ok", snapshot(slot)))
            elif command == "restore":
                restore(slot, value)
                connection.send(("ok", {"observation": policy_observation(slot.obs), "bodies": slot.bodies()}))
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


class BranchPool(steer_sim.SimulationPool):
    """steer_sim.SimulationPool with snapshot / restore commands (its own worker function; steer_sim is unchanged)."""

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
