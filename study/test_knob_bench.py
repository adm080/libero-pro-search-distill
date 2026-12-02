"""CPU checks for knob_bench.py and knob_report.py.

Noise: the 8-direction arm is the production noise exactly; every K gives N(0, I) entries for a fixed u; the
temperature knob scales them by 1 + 0.5 u_T; resampling starts from the scene's base noise; phase blocks are
long_dycors's blocks, and the real run_round gives each query the block of its phase. Loop: the simulator,
policy server and file saving are replaced by a synthetic deterministic objective, so the real main loop runs as is;
the full budget is spent (no early stop) and a crash-resume gives the same log as an uninterrupted run, for every arm.
Report: the distinct-success clustering.
"""
import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import knob_bench as kb  # noqa: E402
import knob_report as kr  # noqa: E402
from long_dycors import BASIS_SEED, knob_block, phase_of  # noqa: E402
from scene_dycors import base_noise  # noqa: E402
from steer_episodes import noise_from_z  # noqa: E402

SCENE = ("libero_spatial_swap", 7, 1116)
REAL_RUN_ROUND = kb.run_round  # the loop tests below replace it


def job(kind, u=None, dirs=8, temperature=1.0, restart=0, attempt=0, blocks=1):
    entry = {"kind": kind, "job": {"suite": SCENE[0], "task_id": SCENE[1], "episode": SCENE[2], "attempt": attempt}}
    if kind == "resample":
        return {**entry, "z": None, "scale": float(temperature), "basis": None}
    z, s = kb.knob_values(u, dirs, temperature, blocks)
    return {**entry, "z": z, "scale": s, "blocks": blocks, "basis": BASIS_SEED + restart}


def test_eight_directions_is_the_production_noise():
    rng = np.random.default_rng(0)
    for restart in (0, 3):
        for query in (0, 7):
            u = rng.uniform(-1, 1, 8)
            ours = kb.episode_noise(job("knob", u, restart=restart), query, 7)
            production = noise_from_z(3.0 * np.clip(u, -1, 1), query, base_noise(7, *SCENE, query), BASIS_SEED + restart)
            assert np.array_equal(ours, production)


def test_every_direction_count_gives_standard_normal_noise():
    rng = np.random.default_rng(1)
    for dirs in (8, 16, 32, 64):
        u = rng.uniform(-1, 1, dirs)
        x = np.stack([kb.episode_noise(job("knob", u, dirs, restart=r), 0, 7) for r in range(150)])
        assert abs(x.mean()) < 0.01 and abs(x.std() - 1) < 0.01, (dirs, x.mean(), x.std())
        # the base noise is fixed per scene, so across bases an entry varies by sqrt(|z|^2 / (1 + |z|^2)) around it
        z2 = float(np.sum((3 * u) ** 2))
        assert abs(x.std(axis=0).mean() - np.sqrt(z2 / (1 + z2))) < 0.02


def test_temperature_knob_scales_the_noise():
    assert kb.knob_values(np.r_[np.zeros(8), -1.0], 8, "knob")[1] == 0.5
    assert kb.knob_values(np.r_[np.zeros(8), 0.0], 8, "knob")[1] == 1.0
    assert kb.knob_values(np.r_[np.zeros(8), 1.0], 8, "knob")[1] == 1.5
    u = np.r_[np.random.default_rng(2).uniform(-1, 1, 8), -1.0]
    x = np.stack([kb.episode_noise(job("knob", u, 8, "knob", restart=r), 0, 7) for r in range(150)])
    assert abs(x.std() - 0.5) < 0.01
    plain = kb.episode_noise(job("knob", np.zeros(9), 8, "knob"), 0, 7)
    assert np.array_equal(plain, base_noise(7, *SCENE, 0))  # u = 0 is plain pi0.5, temperature 1


def test_resample_starts_from_the_base_noise_then_draws_fresh():
    assert np.array_equal(kb.episode_noise(job("resample", attempt=0), 3, 7), base_noise(7, *SCENE, 3))
    a1 = kb.episode_noise(job("resample", attempt=1), 3, 7)
    assert np.array_equal(a1, kb.episode_noise(job("resample", attempt=1), 3, 7))  # deterministic
    assert not np.array_equal(a1, kb.episode_noise(job("resample", attempt=2), 3, 7))
    x = np.stack([kb.episode_noise(job("resample", attempt=n), 0, 7) for n in range(1, 120)])
    assert abs(x.std() - 1) < 0.01
    half = kb.episode_noise(job("resample", temperature=0.75, attempt=1), 3, 7)
    assert np.allclose(half, 0.75 * a1)


def test_phase_blocks_are_long_dycors_blocks():
    rng = np.random.default_rng(3)
    for blocks in (2, 4):
        u = rng.uniform(-1.2, 1.2, 8 * blocks)
        for phase in range(blocks):
            for query in (0, 9):
                ours = kb.episode_noise(job("knob", u, blocks=blocks, restart=2), query, 7, phase)
                theirs = noise_from_z(knob_block({"decision": 3.0 * np.clip(u, -1, 1), "blocks": blocks}, phase),
                                      query, base_noise(7, *SCENE, query), BASIS_SEED + 2)
                assert np.array_equal(ours, theirs)
    u = rng.uniform(-1, 1, 8)
    assert np.array_equal(kb.episode_noise(job("knob", u), 4, 7, 0), kb.episode_noise(job("knob", u), 4, 7, 3))
    a = args("dycors", 8, "knob", phase_blocks=2)
    a.temperature = "knob"
    assert kb.make_plan(a).dim == 17 and kb.protocol_of(a)["phase_blocks"] == 2
    assert "phase_blocks" not in kb.protocol_of(args("dycors"))  # the trials logged before the option still resume


class ScriptedSims:
    """run_round's simulators: nothing moves and nothing succeeds (the policy stand-in scripts the gripper)."""
    def __init__(self, count):
        self.connections = [None] * count

    def call(self, command, values, timeout=300):
        obs = {"image": np.zeros((2, 2, 3), np.uint8), "wrist_image": np.zeros((2, 2, 3), np.uint8), "state": np.zeros(8)}
        bodies = {"pos": [[0.0, 0.0, 0.0]], "eef": [0.0, 0.0, 0.1], "names": ["bowl"]}
        if command == "prepare":
            return {w: {"observation": obs, "instruction": "task", "bodies": bodies, "initial_observation_sha256": "x"}
                    for w in values}
        if command == "step":
            return {w: {"observation": obs, "success": False, "bodies": bodies} for w in values}
        return {w: {"goal": []} for w in values}


class GripperScript:
    """Policy stand-in: the gripper closes for steps 20-59 and 120-139 of the episode; keeps the noise it was given."""
    def __init__(self):
        self.noise = []

    def infer(self, batch, prompts, ids, noise):
        steps = 5 * len(self.noise) + np.arange(50)
        self.noise.append(noise)
        actions = np.zeros((len(noise), 50, 7), np.float32)
        actions[:, :, -1] = np.where(((steps >= 20) & (steps < 60)) | ((steps >= 120) & (steps < 140)), 1.0, -1.0)
        return {"actions": actions}


def test_run_round_steers_each_phase_with_its_block():
    executed = [[0] * 6 + [1.0 if 20 <= t < 60 or 120 <= t < 140 else -1.0] for t in range(220)]
    rng = np.random.default_rng(4)
    for blocks, counts in ((2, [5, 39]), (4, [5, 8, 12, 19])):  # 44 queries of 5 steps in Spatial's 220
        jobs = [{"worker": w, **job("knob", rng.uniform(-1, 1, 8 * blocks), blocks=blocks)} for w in range(2)]
        client = GripperScript()
        out = REAL_RUN_ROUND(ScriptedSims(2), client, jobs, 7, 5, "outcome")
        assert len(client.noise) == 44
        for q, noise in enumerate(client.noise):
            phase = phase_of(executed[:5 * q], blocks)
            for w in range(2):
                assert np.array_equal(noise[w], kb.episode_noise(jobs[w], q, 7, phase)), (blocks, q, w)
        assert all(out[w][0]["phase_queries"] == counts for w in range(2)), out[0][0]["phase_queries"]
    shared = [{"worker": w, **job("knob", rng.uniform(-1, 1, 8))} for w in range(2)]
    out = REAL_RUN_ROUND(ScriptedSims(2), GripperScript(), shared, 7, 5, "outcome")
    assert "phase_queries" not in out[0][0]


def args(method, dirs=8, temperature="1.0", budget=48, output="x", objective="progress", phase_blocks=1,
         min_restart_evals=0):
    return argparse.Namespace(scene=":".join(map(str, SCENE)), method=method, dirs=dirs, temperature=temperature,
                              budget=budget, objective=objective, same_basis=False, workers=8, replan=5, seed=7,
                              stream=0, port=0, output=output, phase_blocks=phase_blocks,
                              min_restart_evals=min_restart_evals)


def test_long_restarts_wait_for_min_evals_and_bounce_the_step_size():
    tmp = Path(tempfile.mkdtemp())
    try:
        def restart_lengths(folder):
            restarts = [r[1] for r in rows_of(folder)]
            return [restarts.count(k) for k in range(max(restarts) + 1)]
        assert run_main(args("dycors", 8, budget=400, output=str(tmp / "prod")))
        assert min(restart_lengths(tmp / "prod")[:-1]) < 150  # production restarts sooner on this objective
        a = args("dycors", 8, budget=400, output=str(tmp / "long"), min_restart_evals=150)
        assert run_main(a)
        assert all(n >= 150 for n in restart_lengths(tmp / "long")[:-1]), restart_lengths(tmp / "long")
        rows = [json.loads(l) for l in (tmp / "long" / "episodes.jsonl").read_text().splitlines()]
        sigmas = [r["proposal"]["sigma"] for r in rows if r["proposal"]["phase"] == "dycors" and r["restart"] == 0]
        # the floor is reached while a round is recorded and the bounce resets it before the next proposal, so the
        # proposals show one halving above the floor, then the initial step size again in the same restart
        floor = kb.SIGMA_INIT / 2 ** 6
        low = next(i for i, s in enumerate(sigmas) if s <= 2 * floor * (1 + 1e-9))
        assert kb.SIGMA_INIT in sigmas[low:]
        assert json.loads((tmp / "long" / "protocol.json").read_text())["min_restart_evals"] == 150
        assert kr.score_trial(tmp / "long")["arm"] == "dycors-8, restarts >= 150"
        assert not run_main(args("dycors", 8, budget=400, output=str(tmp / "resumed"), min_restart_evals=150),
                            crash_after=9)
        assert run_main(args("dycors", 8, budget=400, output=str(tmp / "resumed"), min_restart_evals=150))
        assert rows_of(tmp / "resumed") == rows_of(tmp / "long")
    finally:
        shutil.rmtree(tmp)


def test_plan_dimensions_and_design():
    a = args("dycors", 32, "knob")
    a.temperature = "knob"
    plan = kb.make_plan(a)
    assert plan.dim == 33 and len(plan.design) == 1 + 2 * 34  # x = 0 first, then the symmetric Latin hypercube
    picks = plan.propose(8)
    assert all(np.all(np.abs(x) <= 1) and len(x) == 33 for x, _ in picks)
    a = args("resample")
    a.temperature = 1.0
    assert kb.make_plan(a).propose(8)[0][0].shape == (0,)


class Crash(Exception):
    pass


def fake_run_round(crash_after=None):
    calls = {"n": 0}
    center = np.linspace(-0.6, 0.6, 64)

    def run(pool, client, jobs, seed, replan, objective):
        calls["n"] += 1
        if crash_after is not None and calls["n"] > crash_after:
            raise Crash()
        out = {}
        for j in jobs:
            if j["kind"] == "resample":
                draw = kb.episode_noise(j, 0, seed)[0, 0]
                score = float(np.exp(-abs(draw - 2.0)))
            else:
                z = np.asarray(j["z"]) / 3.0
                score = float(np.exp(-np.sum((z - center[:len(z)]) ** 2) / 4)) * j["scale"] ** 0.1
            success = score > 0.8
            path = [[0.01 * j["job"]["attempt"], 0.0, 0.1]] * 3
            r = {"success": success, "steps": 220 if not success else 120, "goal_fraction": float(success),
                 "min_unsatisfied_xy_distance": 0.0, "goal": [], "eef_path": path, "first_close": None,
                 "final_bodies": [], "initial_observation_sha256": "x", "instruction": "task",
                 "score": 1.0 if success else 0.9 * score,
                 "milestones": {"reach:0": float(score > 0.3), "grasp:0": float(score > 0.5), "toward:0": score,
                                "satisfied:0": float(success), "distractor": float(score < 0.1)}}
            out[j["worker"]] = (r, {})
        return out
    return run


class FakeClient:
    def __init__(self, port):
        self.metadata = {"checkpoint": "fake", "expert_weights": None, "adapter": None}


class FakePool:
    def __init__(self, count, kind):
        self.connections = [None] * count

    def close(self):
        pass


def run_main(a, crash_after=None):
    kb.activate = lambda kind: None
    kb.PolicyClient, kb.SimulationPool = FakeClient, FakePool
    kb.save_trajectory = lambda out, row, rec: None
    kb.run_round = fake_run_round(crash_after)
    try:
        kb.main(a)
    except Crash:
        return False
    return True


def rows_of(folder):
    rows = [json.loads(l) for l in (Path(folder) / "episodes.jsonl").read_text().splitlines()]
    return [(r["attempt"], r["restart"], r["round"], np.round(r["u"], 12).tolist(), r["score"], r["success"]) for r in rows]


def test_full_budget_and_crash_resume_for_every_arm():
    tmp = Path(tempfile.mkdtemp())
    try:
        for method, dirs, temperature, blocks in [
                ("dycors", 8, "1.0", 1), ("dycors", 16, "knob", 1), ("dycors", 32, "1.0", 1), ("dycors", 8, "1.0", 2),
                ("random", 8, "1.0", 1), ("resample", 8, "1.0", 1), ("resample", 8, "0.75", 1)]:
            name = f"{method}-{dirs}-{temperature}-{blocks}"
            assert run_main(args(method, dirs, temperature, output=str(tmp / f"{name}-a"), phase_blocks=blocks))
            whole = rows_of(tmp / f"{name}-a")
            assert len(whole) == 48 and [r[0] for r in whole] == list(range(48))  # the full budget, no early stop
            assert not run_main(args(method, dirs, temperature, output=str(tmp / f"{name}-b"), phase_blocks=blocks),
                                crash_after=3)
            assert run_main(args(method, dirs, temperature, output=str(tmp / f"{name}-b"), phase_blocks=blocks))
            assert rows_of(tmp / f"{name}-b") == whole, name
            assert (tmp / f"{name}-b" / "completion.json").exists()
        rep = kr.score_trial(tmp / "dycors-8-1.0-1-a")
        assert rep["evaluations"] == 48 and rep["arm"] == "dycors-8"
        assert kr.score_trial(tmp / "dycors-8-1.0-2-a")["arm"] == "dycors-8x2 phases"
    finally:
        shutil.rmtree(tmp)


def test_novelty_objective_scores_repeats_as_near_misses_and_resumes():
    tmp = Path(tempfile.mkdtemp())
    try:
        assert run_main(args("dycors", 8, "1.0", budget=64, output=str(tmp / "a"), objective="novelty"))
        rows = [json.loads(l) for l in (tmp / "a" / "episodes.jsonl").read_text().splitlines()]
        wins = [r for r in rows if r["success"]]
        assert wins and all("novel" in r for r in wins)
        assert all(r["score"] == (1.0 if r["novel"] else kb.DUPLICATE_SCORE) for r in wins)
        kept = []  # the fake paths sit 1 cm apart per attempt: check the 2 cm rule independently
        for r in wins:
            q = kr.resample_path(r["eef_path"])
            new = all(np.sqrt(((q - k) ** 2).sum(1).mean()) >= 0.02 for k in kept)
            assert new == r["novel"]
            kept += [q] if new else []
        assert not run_main(args("dycors", 8, "1.0", budget=64, output=str(tmp / "b"), objective="novelty"), crash_after=3)
        assert run_main(args("dycors", 8, "1.0", budget=64, output=str(tmp / "b"), objective="novelty"))
        assert rows_of(tmp / "b") == rows_of(tmp / "a")
    finally:
        shutil.rmtree(tmp)


def test_worker_failures_redo_the_round_and_other_errors_stop():
    tmp = Path(tempfile.mkdtemp())
    try:
        assert run_main(args("dycors", 8, "1.0", output=str(tmp / "a")))
        for failure in (EOFError(), RuntimeError("Simulator worker 4: Traceback ... AttributeError: 'tuple_iterator'")):
            inner, raised = fake_run_round(), {"n": 0}

            def flaky(*x, failure=failure):
                if raised["n"] == 0 and kb.run_round.calls > 3:
                    raised["n"] = 1
                    raise failure
                return inner(*x)
            kb.activate = lambda kind: None
            kb.PolicyClient, kb.SimulationPool = FakeClient, FakePool
            kb.save_trajectory = lambda out, row, rec: None
            kb.run_round = lambda *x: (setattr(kb.run_round, "calls", kb.run_round.calls + 1), flaky(*x))[1]
            kb.run_round.calls = 0
            out = tmp / type(failure).__name__
            kb.main(args("dycors", 8, "1.0", output=str(out)))
            assert raised["n"] == 1 and rows_of(out) == rows_of(tmp / "a")
        for other in (ValueError("bad job"), RuntimeError("policy server: shape mismatch")):
            assert not kb.worker_failure(other)
    finally:
        shutil.rmtree(tmp)


def test_milestone_score_ranks_the_right_item_above_the_easy_half_and_a_wrong_item():
    # Long 6 counts after 200 tries: the mug on the plate in ~70%, the pudding grasped in ~2%
    counts = {"reach:0": 140, "grasp:0": 140, "toward:0": 130, "satisfied:0": 140,
              "reach:1": 6, "grasp:1": 3, "toward:1": 1, "satisfied:1": 0}
    easy_half_wrong_item = {"reach:0": 1, "grasp:0": 1, "toward:0": 0.9, "satisfied:0": 1,
                            "reach:1": 0, "grasp:1": 0, "toward:1": 0, "satisfied:1": 0, "distractor": 1}
    right_item_wrong_place = {"reach:0": 0, "grasp:0": 0, "toward:0": 0, "satisfied:0": 0,
                              "reach:1": 1, "grasp:1": 1, "toward:1": 0.1, "satisfied:1": 0, "distractor": 0}
    both_halves_started = {**easy_half_wrong_item, "distractor": 0, "reach:1": 1, "grasp:1": 1, "toward:1": 0.3}
    a, b, c = (kb.milestone_score(e, counts, 200) for e in (easy_half_wrong_item, right_item_wrong_place,
                                                             both_halves_started))
    assert c > b > a and c < 0.95, (a, b, c)
    assert abs(kb.milestone_score({**easy_half_wrong_item, "distractor": 0}, counts, 200) - 2 * a) < 1e-12
    # with no history every event weighs the same
    assert abs(kb.milestone_score({"reach:0": 1, "grasp:0": 0, "distractor": 0}, {}, 0) - 0.95 / 2) < 1e-12


def test_milestones_from_a_trajectory():
    def episode(carry):  # the hand comes down on body `carry` (0 = pudding, 1 = red mug) and lifts it
        start = np.array([[-0.2, 0.0, 0.02], [0.0, 0.1, 0.02]])
        T = 20
        eef = np.zeros((T + 1, 3))
        pos = np.repeat(start[None], T + 1, axis=0)
        for t in range(T + 1):
            above = start[carry] + [0, 0, 0.03]
            eef[t] = above + [0, 0, 0.01 * max(t - 5, 0)]
            if t > 5:
                pos[t, carry] = eef[t] - [0, 0, 0.03]
        action = np.zeros((T, 7))
        action[:, -1] = np.where(np.arange(T) >= 5, 1.0, -1.0)
        return {"body_pos": pos, "eef": eef, "action": action, "body_names": ["pudding", "red_mug"]}
    goal = [{"predicate": ["on", "pudding", "plate_right_region"], "satisfied": False, "xy_distance": 0.30,
             "joint_remaining": None}]
    wrong = kb.milestones(goal, episode(1))
    assert wrong == {"satisfied:0": 0.0, "reach:0": 0.0, "grasp:0": 0.0, "toward:0": 0.0, "distractor": 1.0}, wrong
    right = kb.milestones(goal, episode(0))
    assert right["reach:0"] == right["grasp:0"] == 1.0 and right["toward:0"] > 0 and right["distractor"] == 0.0
    fixture = kb.milestones([{"predicate": ["open", "drawer"], "satisfied": False, "xy_distance": None,
                              "joint_remaining": 0.25}], episode(0))
    assert fixture == {"satisfied:0": 0.0, "joint:0": 0.75, "distractor": 1.0}  # nothing named: carrying is wrong


def test_milestone_objective_full_budget_and_resume():
    tmp = Path(tempfile.mkdtemp())
    try:
        for objective in ("milestone", "milestone-novelty"):
            a = args("dycors", 8, budget=160, output=str(tmp / f"{objective}-a"), objective=objective,
                     min_restart_evals=60)
            assert run_main(a)
            rows = [json.loads(l) for l in (tmp / f"{objective}-a" / "episodes.jsonl").read_text().splitlines()]
            assert len(rows) == 160
            for k, r in enumerate(rows):  # each logged score uses the counts of the rounds before it
                before = [q for q in rows if q["round"] < r["round"]]
                expected = kb.row_score(r, *kb.milestone_counts(before), objective.endswith("novelty"))
                assert abs(r["score"] - expected) < 1e-12, (objective, k)
            assert json.loads((tmp / f"{objective}-a" / "protocol.json").read_text())["distractor_factor"] == 0.5
            assert not run_main(args("dycors", 8, budget=160, output=str(tmp / f"{objective}-b"), objective=objective,
                                     min_restart_evals=60), crash_after=7)
            assert run_main(args("dycors", 8, budget=160, output=str(tmp / f"{objective}-b"), objective=objective,
                                 min_restart_evals=60))
            assert rows_of(tmp / f"{objective}-b") == rows_of(tmp / f"{objective}-a"), objective
    finally:
        shutil.rmtree(tmp)


def test_unanswered_server_requests_are_retried():
    import urllib.error

    class Flaky:
        def __init__(self, failures, error):
            self.calls, self.failures, self.error = 0, failures, error

        def infer(self, *args):
            self.calls += 1
            if self.calls <= self.failures:
                raise self.error
            return {"actions": args}
    timeout = urllib.error.URLError(TimeoutError(10060, "no answer"))
    client = Flaky(2, timeout)
    assert kb.infer_with_retry(client, "batch", "noise", wait=0) == {"actions": ("batch", "noise")} and client.calls == 3
    for client, calls in ((Flaky(9, timeout), 5), (Flaky(9, urllib.error.HTTPError("u", 500, "err", {}, None)), 1)):
        try:
            kb.infer_with_retry(client, "batch", wait=0)
            assert False, "should have raised"
        except urllib.error.URLError:
            assert client.calls == calls  # gives up after 5 tries; a server error is not retried


def test_distinct_success_clustering():
    base = [[0.0, 0.0, 0.1], [0.1, 0.0, 0.1], [0.2, 0.0, 0.1]]
    shifted = [[x, y + 0.03, z] for x, y, z in base]
    assert kr.distinct_count([base, base, base], 0.02) == 1
    assert kr.distinct_count([base, shifted], 0.02) == 2
    assert kr.distinct_count([base, shifted], 0.04) == 1
    longer = [[0.0, 0.0, 0.1], [0.05, 0.0, 0.1], [0.1, 0.0, 0.1], [0.15, 0.0, 0.1], [0.2, 0.0, 0.1]]
    assert kr.distinct_count([base, longer], 0.01) == 1  # same path at a different sampling rate


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
