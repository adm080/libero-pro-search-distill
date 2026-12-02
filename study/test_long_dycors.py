"""CPU checks for long_dycors.py: Latin hypercube, budget, restarts, and crash-resume = uninterrupted run.

The simulator, policy server and file saving are replaced by a synthetic deterministic objective per
scene (a small success ball inside a smooth partial-credit bowl), so the real main loop runs as is.
"""
import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import long_dycors as ld  # noqa: E402

# (suite, scene) -> centre of the success ball; the Long scene's ball lies outside the box (never solvable).
CENTERS = {("libero_goal_swap", 1000): np.full(8, 0.55), ("libero_object_swap", 1001): np.linspace(-0.7, 0.7, 8),
           ("libero_10_swap", 1000): np.full(8, 3.0)}


class Crash(Exception):
    pass


def fake_run_round(crash_after=None):
    calls = {"n": 0}

    def run(pool, client, jobs, seed, replan):
        calls["n"] += 1
        if crash_after is not None and calls["n"] > crash_after:
            raise Crash()
        out = {}
        for j in jobs:
            gap = float(np.linalg.norm(np.asarray(j["u"]) - CENTERS[(j["job"]["suite"], j["job"]["episode"])]))
            r = {"success": gap < 0.3, "steps": 100, "goal_fraction": float(gap < 0.3),
                 "min_unsatisfied_xy_distance": 0.0 if gap < 0.3 else 0.04 * gap,
                 "initial_observation_sha256": "x", "instruction": "test"}
            r["score"] = ld.outcome_score(r)
            out[j["worker"]] = (r, {})
        return out
    return run


def patch(run_round):
    ld.run_round = run_round
    ld.activate = lambda kind: None
    ld.PolicyClient = lambda port: None
    ld.save_episode = lambda out, row, rec, instruction: None

    class Pool:
        def __init__(self, n, kind):
            self.connections = [None] * n

        def close(self):
            pass
    ld.SimulationPool = Pool


def args(out, budget):
    return argparse.Namespace(scenes=["libero_goal_swap:2:1000", "libero_object_swap:4:1001", "libero_10_swap:0:1000"],
                              budget=budget,
                              target=3, workers=8, replan=5, seed=7, stream=0, method="dycors", allow_official=False, port=0, output=str(out))


def rows(out):
    return {tag: [json.loads(l) for l in (out / tag / "episodes.jsonl").read_text().splitlines()]
            for tag in ["goal-2-1000", "object-4-1001", "long-0-1000"]}


def main():
    rng = np.random.default_rng(0)
    X = ld.slhd(18, 8, rng)
    assert X.shape == (18, 8) and np.all(np.abs(X) <= 1)
    for j in range(8):
        assert np.allclose(np.sort(X[:, j]), np.linspace(-1, 1, 18)), "not a Latin hypercube"
    assert np.allclose(np.sort(X, axis=0), np.sort(-X, axis=0)), "not symmetric"
    print("Latin hypercube ok: 18 levels per coordinate, symmetric, full rank with a linear tail")

    tmp = Path(tempfile.mkdtemp())
    try:
        patch(fake_run_round())
        ld.main(args(tmp / "straight", 400))
        a = rows(tmp / "straight")
        patch(fake_run_round(crash_after=7))
        try:
            ld.main(args(tmp / "resumed", 400))
        except Crash:
            pass
        patch(fake_run_round())
        ld.main(args(tmp / "resumed", 400))
        b = rows(tmp / "resumed")
        for tag in a:
            ua, ub = [r["u"] for r in a[tag]], [r["u"] for r in b[tag]]
            assert len(ua) == len(ub) and np.allclose(ua, ub), f"{tag}: resumed run differs"
            assert a[tag][0]["proposal"]["phase"] == "design" and np.allclose(a[tag][0]["u"], 0), "x = 0 first"
            restarts = max(r["restart"] for r in a[tag])
            for k in range(1, restarts + 1):  # every restart opens with a fresh 18-point design
                phases = [r["proposal"]["phase"] for r in a[tag] if r["restart"] == k][:18]
                assert phases == ["design"] * len(phases), f"{tag}: restart {k} does not start with its design"
            succ = [r["attempt"] for r in a[tag] if r["success"]]
            print(f"{tag}: {len(ua)} evaluations, {restarts} restarts, successes at {succ}; resumed run identical")
            assert len(ua) <= 400
        assert max(r["restart"] for r in a["long-0-1000"]) >= 2 and len(a["long-0-1000"]) == 400, "restarts not exercised"
        # Second stream on another PC: no x = 0, its own designs; a stop file caps the first stream.
        patch(fake_run_round())
        one = argparse.Namespace(scenes=["libero_10_swap:0:1000"], budget=200, target=3, workers=8, replan=5, seed=7,
                                 stream=0, method="dycors", allow_official=False, port=0, output=str(tmp / "s0"))
        (tmp / "s0").mkdir()
        (tmp / "s0" / "stop_after.json").write_text(json.dumps({"long-0-1000": 50}))
        ld.main(one)
        s0 = [json.loads(l) for l in (tmp / "s0" / "long-0-1000" / "episodes.jsonl").read_text().splitlines()]
        assert len(s0) == 50, f"stop file ignored: {len(s0)} evaluations"
        ld.main(argparse.Namespace(**{**vars(one), "stream": 1, "output": str(tmp / "s1"), "budget": 40}))
        s1 = [json.loads(l) for l in (tmp / "s1" / "long-0-1000" / "episodes.jsonl").read_text().splitlines()]
        assert len(s1) == 40 and not np.allclose(s1[0]["u"], 0), "stream 1 must skip x = 0"
        assert not np.allclose(s1[0]["u"], s0[1]["u"]), "stream 1 must draw its own design"
        print("stop file caps a run at 50; stream 1 ran 40 with its own design and no x = 0")
        # Random-search control: x = 0 first, then uniform points; resumable like DYCORS.
        rnd = argparse.Namespace(**{**vars(one), "method": "random", "output": str(tmp / "rand"), "budget": 120})
        patch(fake_run_round(crash_after=5))
        try:
            ld.main(rnd)
        except Crash:
            pass
        patch(fake_run_round())
        ld.main(rnd)
        rr = [json.loads(l) for l in (tmp / "rand" / "long-0-1000" / "episodes.jsonl").read_text().splitlines()]
        straight = argparse.Namespace(**{**vars(rnd), "output": str(tmp / "rand2")})
        ld.main(straight)
        r2 = [json.loads(l) for l in (tmp / "rand2" / "long-0-1000" / "episodes.jsonl").read_text().splitlines()]
        assert len(rr) == 120 and np.allclose(rr[0]["u"], 0) and np.allclose([r["u"] for r in rr], [r["u"] for r in r2])
        assert {r["proposal"]["phase"] for r in rr[1:]} == {"random"}
        print("random control: x = 0 then uniform points, budget respected, resumed run identical")
    finally:
        shutil.rmtree(tmp)
    print("OK")


if __name__ == "__main__":
    main()
