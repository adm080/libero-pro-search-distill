"""Outcome memory v2: replication and a posterior gate against the winner's curse.

Diagnosis from runs/pro-position-noise (v1): x = 0 was evaluated once per task and
most steered decisions once each, so the deployment gate compared a one-sample
estimate of the pretrained policy with the luckiest of ~19 one-sample estimates.
Decisions the memory deployed had 45% (DYCORS) / 54% (random) adaptation success
but 27% / 21% held-out success. v2 keeps the v1 surface and DYCORS proposals and
changes three things, fixed before any v2 outcome was seen:

1. Schedule: x = 0 at attempts 0, 4, 8, 12; the current incumbent is re-tested at
   the last `confirm` attempts; DYCORS proposals elsewhere.
2. Early stop: a task with no success after `stop_after` attempts stops adapting
   and deploys x = 0 (deterministic failures are not reachable through this lever).
3. Deployment: kernel-weighted Beta posteriors over binary success. A steered
   decision is deployed only if P(p_u > p_0 | adaptation data) >= `p_better`;
   among those, the one with the highest posterior 10th percentile.
"""
import numpy as np

IDENTITY_ATTEMPTS = (0, 4, 8, 12)


def schedule(attempt, budget, confirm=3):
    if attempt in IDENTITY_ATTEMPTS:
        return "identity"
    if attempt >= budget - confirm:
        return "confirm"
    return "dycors"


def task_stopped(rows, stop_after=10):
    """rows: this task's adaptation records in attempt order."""
    return len(rows) >= stop_after and not any(r["success"] for r in rows)


def beta_posteriors(rows, centers, bandwidth=0.35):
    """Kernel-weighted Beta(1 + sum w y, 1 + sum w (1 - y)) at each decision center."""
    if not rows:
        return np.ones(len(centers)), np.ones(len(centers))
    U = np.stack([np.asarray(r["u"], dtype=float) for r in rows])
    y = np.asarray([float(r["success"]) for r in rows])
    C = np.atleast_2d(centers)
    d2 = ((C[:, None, :] - U[None]) ** 2).sum(-1)
    w = np.exp(-d2 / (2 * bandwidth ** 2))
    return 1 + w @ y, 1 + w @ (1 - y)


def prob_better(a1, b1, a0, b0, draws=4000, rng=None):
    rng = rng or np.random.default_rng(0)
    return float(np.mean(rng.beta(a1, b1, draws) > rng.beta(a0, b0, draws)))


def exploit_v2(rows, dim, p_better=0.8, bandwidth=0.35, seed=0):
    """rows: one task's adaptation records. Returns (u, info)."""
    if not rows:
        return np.zeros(dim), {"gate": "no_memory"}
    rng = np.random.default_rng(seed)
    zero = np.zeros(dim)
    identity = [r for r in rows if np.allclose(r["u"], 0)]
    a0 = 1 + sum(r["success"] for r in identity)
    b0 = 1 + sum(1 - r["success"] for r in identity)
    candidates = {}
    for r in rows:
        if r["success"] and not np.allclose(r["u"], 0):
            candidates[tuple(np.round(r["u"], 9))] = np.asarray(r["u"], dtype=float)
    if not candidates:
        return zero, {"gate": "base_kept", "reason": "no steered success", "identity": [int(a0 - 1), int(a0 + b0 - 2)]}
    C = np.stack(list(candidates.values()))
    a, b = beta_posteriors([r for r in rows if not np.allclose(r["u"], 0)], C, bandwidth)
    lower = np.array([np.quantile(rng.beta(ai, bi, 4000), 0.1) for ai, bi in zip(a, b)])
    best = int(np.argmax(lower))
    pb = prob_better(a[best], b[best], a0, b0, rng=rng)
    info = {"identity": [int(a0 - 1), int(a0 + b0 - 2)], "best_alpha": float(a[best]), "best_beta": float(b[best]),
            "p_better": pb, "lower10": float(lower[best])}
    if pb >= p_better:
        return C[best], {"gate": "memory", **info}
    return zero, {"gate": "base_kept", **info}
