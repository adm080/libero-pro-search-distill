"""Exactness of branch_sim's snapshot / restore (2 simulators, CPU, ~1 min; no policy server needed).

Both workers prepare the same fresh layout with the same seed. Worker 0 runs a fixed action prefix (moves and
gripper toggles, so the gripper's speed-limited command state matters) and snapshots. Then both workers restore the
snapshot and run the same fixed suffix, and worker 0 restores and runs it once more. What branching needs:
  - every restore gives the same observation (objects exactly where they were; the arm within 1 mm of the step's
    observation, which reads kinematics one 2 ms substep behind, see branch_sim's docstring);
  - every restored continuation is bit-identical (bodies, end effector, success flags, observations), on any worker;
  - a continuation that never restored stays within 1 mm of the restored ones (the physics state is the same).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from branch_sim import BranchPool  # noqa: E402
from scene_dycors import FRESH_BASE  # noqa: E402

ROOT = Path(__file__).resolve().parent
SUITE, TASK, SCENE = "libero_spatial_swap", 7, 1116


def actions(n, seed):
    rng = np.random.default_rng(seed)
    a = np.zeros((n, 7))
    a[:, :3] = rng.uniform(-0.6, 0.6, (n, 3))
    a[:, 3:6] = rng.uniform(-0.1, 0.1, (n, 3))
    a[:, 6] = np.where((np.arange(n) // 7) % 2, 1.0, -1.0)  # toggle the gripper every 7 steps
    return a


def run(pool, worker, acts):
    out = []
    for a in acts:
        r = pool.call("step", {worker: a})[worker]
        out.append((np.asarray(r["bodies"]["pos"]), np.asarray(r["bodies"]["eef"]), r["success"],
                    {k: np.asarray(v) for k, v in r["observation"].items()}))
    return out


def same(t1, t2):
    for (p1, e1, s1, o1), (p2, e2, s2, o2) in zip(t1, t2):
        if not (np.array_equal(p1, p2) and np.array_equal(e1, e2) and s1 == s2 and
                all(np.array_equal(o1[k], o2[k]) for k in o1)):
            return False
    return len(t1) == len(t2)


def max_eef_gap(t1, t2):
    return max(float(np.abs(e1 - e2).max()) for (_, e1, _, _), (_, e2, _, _) in zip(t1, t2))


def test_snapshot_restore_is_exact():
    job = {"suite": SUITE, "task_id": TASK, "episode": SCENE, "attempt": 0,
           "scene_file": str((ROOT / f"scenes/{SUITE}-{TASK}-fresh.npz").resolve()), "scene_index": SCENE - FRESH_BASE}
    pool = BranchPool(2, "libero_pro")
    try:
        pool.call("prepare", {0: (job, 7), 1: (job, 7)})
        prefix, suffix = actions(40, 1), actions(40, 2)
        before = run(pool, 0, prefix)
        snap = pool.call("snapshot", {0: None})[0]
        unrestored = run(pool, 0, suffix)
        r = pool.call("restore", {0: snap, 1: snap})
        for w in (0, 1):  # the restored observation is the one the snapshot's step returned
            assert all(np.array_equal(np.asarray(r[w]["observation"][k]), before[-1][3][k]) for k in before[-1][3]), \
                f"worker {w}: the observation after restore differs from the one at the snapshot"
            assert np.array_equal(np.asarray(r[w]["bodies"]["pos"]), before[-1][0]), "objects moved on restore"
        a, b = run(pool, 0, suffix), run(pool, 1, suffix)
        pool.call("restore", {0: snap})
        c = run(pool, 0, suffix)
        assert same(a, b), "restored continuations on two workers diverged"
        assert same(a, c), "a second restore on the same worker diverged"
        # restored vs never restored: physics bit-identical; on PC2 (not PC1) the first camera frame rendered after a
        # restore can differ by +-1 in a few pixels (3 of 196,608 wrist values seen). The policy never sees that
        # frame (it is queried at the restore point and 5 steps later), so allow it in the first step only.
        assert same(a[1:], unrestored[1:]), "the restored continuation differs from the unrestored one after step 1"
        p1, e1, s1, o1 = a[0]
        p2, e2, s2, o2 = unrestored[0]
        assert np.array_equal(p1, p2) and np.array_equal(e1, e2) and s1 == s2, "physics differ at the first step"
        for k in o1:
            d = np.abs(o1[k].astype(np.float64) - o2[k].astype(np.float64))
            assert d.max() <= 1 and (d > 0).sum() <= 64, f"first frame after restore: {k} differs beyond rendering noise"
        moved = np.linalg.norm(a[-1][1] - before[0][1])
        assert moved > 0.02, f"the test actions barely moved the arm ({moved:.3f} m)"
    finally:
        pool.close()


if __name__ == "__main__":
    test_snapshot_restore_is_exact()
    print("ok test_snapshot_restore_is_exact")
