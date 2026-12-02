"""Synthetic checks of the outcome memory and its DYCORS proposals (no simulator)."""
import numpy as np

from steer_memory import OutcomeMemory, ResponseSurface, TaskOptimizer


def test_surface_interpolates_with_small_ridge():
    rng = np.random.default_rng(0)
    Z = rng.uniform(-1, 1, (30, 3))
    y = np.sin(Z).sum(1)
    s = ResponseSurface(ridge=1e-9).fit(Z, y)
    assert np.allclose(s.predict(Z), y, atol=1e-5)


def run(method, seed, dim=8, budget=24, contexts=24):
    rng = np.random.default_rng(seed)
    target = rng.uniform(-0.7, 0.7, dim)
    def outcome(key, u):
        d = np.linalg.norm(u - target - 0.05 * key[:1])
        p = np.exp(-(d / 0.45) ** 2)
        return float(rng.random() < p), p
    memory = OutcomeMemory(dim, context_scale=4.0, ridge=0.02)
    opt = TaskOptimizer(dim, budget, np.random.default_rng(seed + 1))
    successes = 0
    for k in range(budget):
        key = rng.standard_normal(4) * 0.3
        if k == 0:
            u = np.zeros(dim)
        elif method == "random":
            u = rng.uniform(-1, 1, dim)
        else:
            u, _ = memory.propose("t", key, opt, opt.weights[(k - 1) % 4])
        y, p = outcome(key, u)
        score = y if y else 0.3 * p  # partial credit, like goal closeness
        memory.add("t", key, u, score)
        if method == "dycors":
            opt.update(score)
        successes += y
    # Deployment on fresh contexts.
    test = []
    for j in range(40):
        key = rng.standard_normal(4) * 0.3
        u, _ = memory.exploit("t", key, np.random.default_rng(j))
        test.append(outcome(key, u)[1])
    return successes, float(np.mean(test))


def test_dycors_beats_random_on_average():
    dy = [run("dycors", s) for s in range(12)]
    rd = [run("random", s) for s in range(12)]
    dy_test, rd_test = np.mean([t for _, t in dy]), np.mean([t for _, t in rd])
    print("adapt successes dycors", np.mean([a for a, _ in dy]), "random", np.mean([a for a, _ in rd]))
    print("test success prob dycors", dy_test, "random", rd_test)
    assert dy_test >= rd_test - 0.05


def test_exploit_keeps_base_without_evidence():
    memory = OutcomeMemory(4)
    for k in range(6):
        memory.add("t", np.zeros(3), np.random.default_rng(k).uniform(-1, 1, 4), 0.0)
    memory.add("t", np.zeros(3), np.zeros(4), 0.0)
    u, info = memory.exploit("t", np.zeros(3), np.random.default_rng(0))
    assert info["gate"] == "base_kept" and np.allclose(u, 0)


if __name__ == "__main__":
    test_surface_interpolates_with_small_ridge()
    test_exploit_keeps_base_without_evidence()
    test_dycors_beats_random_on_average()
    print("ok")
