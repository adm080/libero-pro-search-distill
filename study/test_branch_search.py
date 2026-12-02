"""branch_search.py with real simulators and a fake deterministic policy (CPU, a few minutes, no policy server).

Checks the machinery (asynchronous slots, nodes, branching, the step budget, the rows knob_report reads) and the claim
that makes branched successes usable as training data: a branched rollout's whole action sequence, replayed from the
scene's start with no restore at all, reproduces it bit-exactly.
"""
import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import branch_search as bs  # noqa: E402
import knob_report as kr  # noqa: E402
from branch_sim import BranchPool  # noqa: E402
from scene_dycors import FRESH_BASE  # noqa: E402

ROOT = Path(__file__).resolve().parent
SCENE = ("libero_spatial_swap", 7, 1116)


class FakeClient:
    """Actions are a fixed function of the noise: different noise, different motion; nothing learned."""

    def __init__(self, port):
        self.metadata = {"checkpoint": "fake", "expert_weights": None}

    def infer(self, batch, prompts, seeds, noise):
        noise = np.asarray(noise, dtype=np.float64)
        actions = np.zeros((len(noise), 50, 7))
        actions[:, :, :3] = 0.4 * np.tanh(noise[:, :, :3])
        actions[:, :, 6] = np.where(noise[:, :, 6] > 0.8, 1.0, -1.0)
        return {"actions": actions}


def test_branching_runs_and_branched_rollouts_replay_exactly():
    tmp = Path(tempfile.mkdtemp())
    try:
        bs.PolicyClient = FakeClient
        a = argparse.Namespace(scene=":".join(map(str, SCENE)), temperature=1.0, p_fresh=0.3, stride=2, keep=8,
                               tau=0.1, budget_steps=2500, workers=2, replan=5, seed=7, save_all=True, port=0,
                               output=str(tmp / "run"))
        bs.main(a)
        rows = [json.loads(l) for l in (tmp / "run" / "episodes.jsonl").read_text().splitlines()]
        assert sum(r["own_steps"] for r in rows) >= 2500 - 2 * 220  # the budget is spent (slots stop launching)
        branched = [r for r in rows if r["parent"] is not None]
        assert branched and all(r["start_query"] > 0 for r in branched), "no rollout branched"
        assert all(r["steps"] <= 220 for r in rows)
        rep = kr.score_trial(tmp / "run")
        assert rep["evaluations"] == len(rows)
        r = max(branched, key=lambda r: r["start_query"])
        with np.load(tmp / "run" / "rollouts" / f"rollout{r['rollout']:05d}.npz") as f:
            saved = {k: f[k] for k in f.files}
        job = {"suite": SCENE[0], "task_id": SCENE[1], "episode": SCENE[2], "attempt": 0,
               "scene_file": str((ROOT / f"scenes/{SCENE[0]}-{SCENE[1]}-fresh.npz").resolve()),
               "scene_index": SCENE[2] - FRESH_BASE}
        pool = BranchPool(1, "libero_pro")
        try:
            pool.call("prepare", {0: (job, 7)})
            for act in saved["action"]:
                res = pool.call("step", {0: act})[0]
            assert np.array_equal(np.asarray(res["bodies"]["pos"], dtype=np.float32), saved["body_pos"][-1]), \
                "replaying a branched rollout from the start did not reproduce it"
            assert np.array_equal(np.asarray(res["bodies"]["eef"], dtype=np.float32), saved["eef"][-1])
        finally:
            pool.close()
        print(f"{len(rows)} rollouts, {len(branched)} branched; replayed rollout {r['rollout']} "
              f"(branched at replan {r['start_query']}) bit-exactly from the start")
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    test_branching_runs_and_branched_rollouts_replay_exactly()
    print("ok")
