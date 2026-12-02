"""Synthetic checks of the v2 schedule and posterior gate."""
import numpy as np

import steer_memory_v2 as v2


def rows_for(identity, steered):
    rows = [{"u": [0.0] * 4, "success": s} for s in identity]
    rows += [{"u": list(u), "success": s} for u, s in steered]
    return rows


def test_schedule():
    kinds = [v2.schedule(a, 20, 3) for a in range(20)]
    assert [a for a, k in enumerate(kinds) if k == "identity"] == [0, 4, 8, 12]
    assert [a for a, k in enumerate(kinds) if k == "confirm"] == [17, 18, 19]


def test_single_lucky_success_does_not_beat_good_base():
    rng = np.random.default_rng(0)
    rows = rows_for([1, 0, 1, 0], [(rng.uniform(-1, 1, 4), int(i == 3)) for i in range(15)])
    u, info = v2.exploit_v2(rows, 4)
    assert info["gate"] == "base_kept" and np.allclose(u, 0)


def test_replicated_cluster_beats_failing_base():
    good = np.array([0.5, -0.5, 0.2, 0.0])
    steered = [(good + 0.02 * k, 1) for k in range(5)] + [(np.random.default_rng(k).uniform(-1, 1, 4), 0) for k in range(8)]
    rows = rows_for([0, 0, 0, 0], steered)
    u, info = v2.exploit_v2(rows, 4)
    assert info["gate"] == "memory" and np.linalg.norm(u - good) < 0.2, info


def test_stop():
    assert v2.task_stopped([{"success": False}] * 10)
    assert not v2.task_stopped([{"success": False}] * 9)
    assert not v2.task_stopped([{"success": False}] * 9 + [{"success": True}])


if __name__ == "__main__":
    test_schedule(); test_single_lucky_success_does_not_beat_good_base()
    test_replicated_cluster_beats_failing_base(); test_stop()
    print("ok")
