"""Outcome memory with an RBF response surface and DYCORS decision selection.

Reinterpretation of the earlier residual memory. The bank no longer stores an
"expert-minus-base" action to be interpolated directly. It stores every attempt,
successes and failures alike: (context key c, decision x, outcome y). A
regularized cubic RBF with a linear tail models y = f(c, x) jointly. A new
decision is chosen by optimizing that surface, DYCORS-style (Regis & Shoemaker
2013): perturb a random subset of the incumbent's coordinates with a
probability that decays over the run, adapt the step size from success/failure
counters, and rank candidates by a weighted mix of predicted outcome and
distance from everything already tried. In deployment the same surface is
exploited (weight 1) behind a do-no-harm gate that falls back to x = 0, the
unmodified pretrained policy.

One DYCORS state is kept per task (instruction). Contexts within a task enter
the surface through a learned-scale context key, so the memory can prefer
different decisions for different starting scenes.
"""
import json
import math

import numpy as np


def cubic(r):
    return r ** 3


class ResponseSurface:
    """Regularized cubic RBF with linear tail over scaled joint inputs."""

    def __init__(self, ridge=0.05):
        self.ridge = ridge
        self.centers = None

    def fit(self, Z, y):
        Z = np.asarray(Z, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        n, d = Z.shape
        self.centers, self.mean = Z, float(np.mean(y))
        if n < 2:
            self.lam, self.tail = np.zeros(n), np.zeros(d + 1)
            self.tail[0] = self.mean
            return self
        r = np.sqrt(np.maximum(((Z[:, None, :] - Z[None]) ** 2).sum(-1), 0))
        phi = cubic(r)
        P = np.hstack([np.ones((n, 1)), Z])
        m = P.shape[1]
        if n <= m:
            # Too few points for the linear tail: constant tail only.
            P = P[:, :1]
            m = 1
        A = np.zeros((n + m, n + m))
        A[:n, :n] = phi + self.ridge * n * np.eye(n)
        A[:n, n:] = P
        A[n:, :n] = P.T
        rhs = np.concatenate([y, np.zeros(m)])
        try:
            sol = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            sol = np.linalg.lstsq(A, rhs, rcond=None)[0]
        self.lam = sol[:n]
        tail = np.zeros(d + 1)
        tail[:m] = sol[n:]
        self.tail = tail
        return self

    def predict(self, Q):
        Q = np.atleast_2d(np.asarray(Q, dtype=np.float64))
        if self.centers is None:
            return np.zeros(len(Q))
        r = np.sqrt(np.maximum(((Q[:, None, :] - self.centers[None]) ** 2).sum(-1), 0))
        P = np.hstack([np.ones((len(Q), 1)), Q])
        return cubic(r) @ self.lam + P @ self.tail


class TaskOptimizer:
    """DYCORS state for one task over a box-bounded decision vector."""

    def __init__(self, dim, budget, rng, sigma_init=0.2, sigma_min_halvings=6,
                 tau_success=3, tau_fail=None, weights=(0.3, 0.5, 0.8, 0.95)):
        self.dim, self.budget, self.rng = dim, budget, rng
        self.sigma = sigma_init
        self.sigma_init = sigma_init
        self.sigma_min = sigma_init * 0.5 ** sigma_min_halvings
        self.sigma_max = 1.0
        self.tau_success = tau_success
        self.tau_fail = tau_fail or max(5, dim)
        self.weights = list(weights)
        self.count_success = self.count_fail = 0
        self.evaluations = 0
        self.best_value = -np.inf
        self.restarts = 0
        self.history = []

    def p_select(self):
        phi0 = min(20.0 / self.dim, 1.0)
        n = self.evaluations
        frac = math.log(n + 1) / math.log(max(self.budget, 2) + 1)
        return max(phi0 * (1 - frac), 1.0 / self.dim)

    def update(self, value, improved_threshold=1e-3):
        """Called with the surrogate-smoothed value of the newest point."""
        self.evaluations += 1
        if value > self.best_value + improved_threshold:
            self.best_value = value
            self.count_success += 1
            self.count_fail = 0
        else:
            self.count_fail += 1
            self.count_success = 0
        if self.count_success >= self.tau_success:
            self.sigma = min(2 * self.sigma, self.sigma_max)
            self.count_success = 0
        if self.count_fail >= self.tau_fail:
            self.sigma = max(self.sigma / 2, self.sigma_min)
            self.count_fail = 0
        self.history.append({"evaluations": self.evaluations, "sigma": self.sigma,
                             "best_value": float(self.best_value)})

    def candidates(self, incumbent, count):
        """DYCORS perturbations in the unit box [-1, 1]^d around the incumbent."""
        X = np.repeat(incumbent[None], count, axis=0)
        mask = self.rng.random((count, self.dim)) < self.p_select()
        empty = ~mask.any(axis=1)
        mask[empty, self.rng.integers(0, self.dim, empty.sum())] = True
        step = self.rng.standard_normal((count, self.dim)) * self.sigma * 2.0  # box width is 2
        X = np.where(mask, X + step, X)
        # Reflect at the bounds, then clip (as pySOT does for its DYCORS strategy).
        X = np.where(X > 1, 2 - X, X)
        X = np.where(X < -1, -2 - X, X)
        return np.clip(X, -1, 1)


class OutcomeMemory:
    """All attempts of all tasks; per-task response surfaces over (context, x)."""

    def __init__(self, dim, context_scale=4.0, ridge=0.05):
        self.dim = dim
        self.context_scale = context_scale
        self.ridge = ridge
        self.rows = []          # dicts: task, key (np), x (np), y (float), meta
        self._surfaces = {}

    def add(self, task, key, x, y, meta=None):
        self.rows.append({"task": task, "key": np.asarray(key, dtype=np.float64),
                          "x": np.asarray(x, dtype=np.float64), "y": float(y), "meta": meta or {}})
        self._surfaces.pop(task, None)

    def task_rows(self, task):
        return [r for r in self.rows if r["task"] == task]

    def joint(self, keys, X):
        keys = np.atleast_2d(keys)
        X = np.atleast_2d(X)
        if len(keys) == 1 and len(X) > 1:
            keys = np.repeat(keys, len(X), axis=0)
        return np.hstack([keys / self.context_scale, X])

    def surface(self, task):
        if task not in self._surfaces:
            rows = self.task_rows(task)
            if not rows:
                return None
            Z = self.joint(np.stack([r["key"] for r in rows]), np.stack([r["x"] for r in rows]))
            self._surfaces[task] = ResponseSurface(self.ridge).fit(Z, [r["y"] for r in rows])
        return self._surfaces[task]

    def predict(self, task, key, X):
        s = self.surface(task)
        if s is None:
            return np.zeros(len(np.atleast_2d(X)))
        return s.predict(self.joint(key, X))

    def min_distance(self, task, key, X, extra=None):
        rows = self.task_rows(task)
        Z = self.joint(key, X)
        points = [self.joint(r["key"], r["x"])[0] for r in rows]
        if extra is not None:
            points.extend(list(np.atleast_2d(extra)))
        if not points:
            return np.full(len(Z), np.inf)
        P = np.stack(points)
        return np.sqrt(((Z[:, None, :] - P[None]) ** 2).sum(-1)).min(axis=1)

    def incumbent(self, task, key):
        rows = self.task_rows(task)
        if not rows:
            return np.zeros(self.dim), -np.inf
        X = np.stack([r["x"] for r in rows])
        values = self.predict(task, key, X)
        best = int(np.argmax(values))
        return X[best].copy(), float(values[best])

    def propose(self, task, key, optimizer, weight, pending=None, n_candidates=None):
        """One DYCORS proposal for this task at this context."""
        incumbent, _ = self.incumbent(task, key)
        n_candidates = n_candidates or min(100 * self.dim, 2000)
        X = optimizer.candidates(incumbent, n_candidates)
        values = self.predict(task, key, X)
        dist = self.min_distance(task, key, X, extra=pending)
        if np.ptp(values) > 1e-12:
            vs = (values.max() - values) / np.ptp(values)     # 0 = best predicted outcome
        else:
            vs = np.zeros(len(X))
        finite = np.isfinite(dist)
        if finite.any() and np.ptp(dist[finite]) > 1e-12:
            vd = (dist.max() - dist) / np.ptp(dist)             # 0 = farthest from tried points
        else:
            vd = np.zeros(len(X))
        score = weight * vs + (1 - weight) * vd
        best = int(np.argmin(score))
        return X[best], {"predicted": float(values[best]), "distance": float(dist[best]),
                         "incumbent": incumbent.tolist(), "weight": weight,
                         "sigma": optimizer.sigma, "p_select": optimizer.p_select()}

    def exploit(self, task, key, rng, n_candidates=2000, sigma=0.15, margin=0.05, kappa=0.3):
        """Deployment choice: maximize a pessimistic value, clip(f) - kappa * distance to tried points.

        Falls back to x = 0 (the unmodified policy) unless the best pessimistic value
        beats x = 0's pessimistic value by `margin`.
        """
        rows = self.task_rows(task)
        if not rows:
            return np.zeros(self.dim), {"gate": "no_memory"}
        incumbent, _ = self.incumbent(task, key)
        X = [np.zeros(self.dim), incumbent] + [r["x"] for r in rows]
        local = incumbent + sigma * 2 * rng.standard_normal((n_candidates, self.dim))
        X = np.clip(np.vstack([np.stack(X), local]), -1, 1)
        predicted = np.clip(self.predict(task, key, X), 0.0, 1.0)
        dist = self.min_distance(task, key, X)
        values = predicted - kappa * dist
        best = int(np.argmax(values))
        base_value = float(values[0])
        info = {"pessimistic_base": base_value, "pessimistic_best": float(values[best]),
                "predicted_best": float(predicted[best]), "distance_best": float(dist[best])}
        if values[best] < base_value + margin:
            return np.zeros(self.dim), {"gate": "base_kept", **info}
        return X[best], {"gate": "memory", **info}

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            for r in self.rows:
                f.write(json.dumps({"task": r["task"], "key": r["key"].tolist(), "x": r["x"].tolist(),
                                    "y": r["y"], "meta": r["meta"]}) + "\n")

    @classmethod
    def load(cls, path, dim, **kw):
        memory = cls(dim, **kw)
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                memory.add(r["task"], r["key"], r["x"], r["y"], r["meta"])
        return memory


class ContextEncoder:
    """PCA key from the policy's own first-observation vision features plus state."""

    def __init__(self, rank=6, state_weight=1.0):
        self.rank, self.state_weight = rank, state_weight

    def fit(self, features, states):
        F = self._units(features)
        self.mean = F.mean(axis=0)
        U, S, Vt = np.linalg.svd(F - self.mean, full_matrices=False)
        self.components = Vt[:self.rank]
        proj = (F - self.mean) @ self.components.T
        self.scale = proj.std(axis=0) + 1e-8
        states = np.asarray(states, dtype=np.float64)
        self.state_mean = states.mean(axis=0)
        self.state_scale = np.maximum(states.std(axis=0), np.asarray([.02, .02, .02, .1, .1, .1, .005, .005]))
        return self

    @staticmethod
    def _units(features):
        x = np.asarray(features, dtype=np.float64).reshape(-1, 2, 2048)
        x = x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)
        return x.reshape(len(x), -1)

    def encode(self, features, state):
        f = (self._units(np.asarray(features)[None]) - self.mean) @ self.components.T / self.scale
        s = (np.asarray(state, dtype=np.float64)[None, :3] - self.state_mean[:3]) / self.state_scale[:3]
        return np.concatenate([f[0], self.state_weight * s[0]])

    def to_dict(self):
        return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in self.__dict__.items()}

    @classmethod
    def from_dict(cls, d):
        e = cls(d["rank"], d["state_weight"])
        for k, v in d.items():
            setattr(e, k, np.asarray(v) if isinstance(v, list) else v)
        return e
