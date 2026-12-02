"""Frozen-policy residual memory, using a local regularized Gaussian RBF.

For a context c, x(c) = k(c,C)^T [K(C,C) + ridge*I]^-1 R.
R contains expert-minus-base motion chunks. A training-only support radius gates
unfamiliar contexts. Robot observations, not simulator object poses, form keys.
"""
import hashlib
import json
from pathlib import Path
import re

import numpy as np


def visual_units(features):
    x = np.asarray(features, dtype=np.float32).reshape(-1, 2, 2048)
    x = x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)
    return x.reshape(len(x), -1)


def fit_encoder(features, states, rank=24):
    visual = visual_units(features).astype(np.float64)
    mean = visual.mean(axis=0)
    centered = visual - mean
    # Dual PCA is inexpensive when demonstrations per task < feature dimension.
    eigenvalues, vectors = np.linalg.eigh(centered @ centered.T)
    ids = np.argsort(eigenvalues)[::-1][:min(rank, len(visual)-1)]
    values = np.maximum(eigenvalues[ids], 1e-12)
    projection = centered.T @ vectors[:, ids] / np.sqrt(values)
    scales = np.sqrt(values / max(1, len(visual)-1))
    scales = np.maximum(scales, scales[0] * 0.02)
    state_floor = np.asarray([.02, .02, .02, .1, .1, .1, .005, .005])
    return {"visual_mean": mean.astype(np.float32),
            "projection": (projection / scales).astype(np.float32),
            "state_mean": np.mean(states, axis=0).astype(np.float32),
            "state_scale": np.maximum(np.std(states, axis=0), state_floor).astype(np.float32)}


def encode(encoder, features, states, state_weight=1.):
    visual = (visual_units(features) - encoder["visual_mean"]) @ encoder["projection"]
    visual /= np.sqrt(visual.shape[1])
    state = (np.atleast_2d(states) - encoder["state_mean"]) / encoder["state_scale"]
    return np.concatenate([visual, state * (state_weight / np.sqrt(state.shape[1]))], axis=-1)


def support_radius(keys, episodes):
    distances = np.sum((keys[:, None] - keys[None]) ** 2, axis=-1)
    distances[np.asarray(episodes)[:, None] == np.asarray(episodes)[None]] = np.inf
    nearest = np.sqrt(np.min(distances, axis=1))
    assert np.isfinite(nearest).all(), "Need multiple training trajectories per instruction"
    return float(max(np.quantile(nearest, .99), 1e-3))


def local_prediction(keys, residuals, query, *, method="rbf", neighbors=16, bandwidth=1., ridge=.01):
    distances = np.sum((keys - query) ** 2, axis=1)
    k = min(neighbors, len(keys))
    ids = np.argpartition(distances, k-1)[:k]
    ids = ids[np.argsort(distances[ids])]
    nearest = float(np.sqrt(distances[ids[0]]))
    if method == "nearest":
        return residuals[ids[0]], nearest
    if method != "rbf":
        raise ValueError(method)
    centers = keys[ids].astype(np.float64)
    pairwise = np.sum((centers[:, None] - centers[None]) ** 2, axis=-1)
    # This is an RBF linear system, not normalized nearest-neighbor averaging.
    kernel = np.exp(-pairwise / (2 * bandwidth**2))
    kernel.flat[::k+1] += ridge
    query_kernel = np.exp(-distances[ids] / (2 * bandwidth**2))
    weights = np.linalg.solve(kernel, query_kernel)
    estimate = np.tensordot(weights, residuals[ids], axes=(0, 0))
    assert np.isfinite(estimate).all()
    return estimate, nearest


def residual_prediction(bank, features, state, config):
    query = encode(bank, np.asarray(features)[None], np.asarray(state)[None], config["state_weight"])[0]
    delta, distance = local_prediction(bank["keys"], bank["residuals"], query,
                                       method=config["method"], neighbors=config["neighbors"],
                                       bandwidth=config["bandwidth"], ridge=config["ridge"])
    radius = float(bank["support_radius"])
    gate = np.exp(-.5 * (distance / radius)**2) if distance <= 2 * radius else 0.
    return delta, float(gate), distance


def normalize_prompt(value):
    return re.sub(r"\s+", " ", str(value).lower().strip().rstrip(".!?"))


class RBFMemory:
    def __init__(self, path, method="rbf"):
        self.path = Path(path)
        self.manifest = json.loads((self.path / "manifest.json").read_text())
        self.config = self.manifest["selected"][method]
        self.hash = hashlib.sha256((self.path / "manifest.json").read_bytes()).hexdigest()
        self.prompts = {normalize_prompt(p): int(t) for t, p in self.manifest["prompts"].items()}
        self.banks = {}
        for task_id in self.prompts.values():
            p = self.path / f"task-{task_id:02d}-weight-{self.config['state_weight']:g}.npz"
            expected = self.manifest["files"][p.name]
            assert hashlib.sha256(p.read_bytes()).hexdigest() == expected, f"Changed bank file: {p}"
            with np.load(p, allow_pickle=False) as data:
                self.banks[task_id] = {k: data[k] for k in data.files}

    def task_id(self, prompt):
        text = normalize_prompt(prompt)
        if text in self.prompts:
            return self.prompts[text]
        # LIBERO-Plus upstream appends variant tokens to non-language prompts.
        # Match only an observed instruction prefix; never consult task metadata.
        matches = [(len(p), t) for p, t in self.prompts.items() if text.startswith(p + " ")]
        return max(matches)[1] if matches else None

    def apply(self, base_actions, features, state, prompt):
        result = np.asarray(base_actions, dtype=np.float32).copy()
        task_id = self.task_id(prompt)
        if task_id is None:
            return result, {"gate": 0., "distance": None, "matched_instruction": False, "correction_norm": 0.}
        delta, gate, distance = residual_prediction(self.banks[task_id], features, state, self.config)
        correction = self.config["alpha"] * gate * np.clip(delta, -self.config["clip"], self.config["clip"])
        # Preserve the pretrained gripper decision; interpolate continuous motion.
        result[:10, :6] += correction
        return result, {"gate": gate, "distance": distance, "matched_instruction": True,
                        "correction_norm": float(np.linalg.norm(correction)), "task_id": task_id}
