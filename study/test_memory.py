"""Numerical and data-boundary checks for the memory algorithm."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from rbf_memory import encode, fit_encoder, local_prediction, support_radius, RBFMemory


class MemoryTests(unittest.TestCase):
    def test_exact_rbf_interpolates_centers(self):
        centers = np.asarray([[-1.], [0.], [1.]])
        values = np.sin(centers)
        for i, point in enumerate(centers):
            pred, _ = local_prediction(centers, values, point, neighbors=3, ridge=0.)
            np.testing.assert_allclose(pred, values[i], atol=1e-10)

    def test_interpolates_unseen_contexts(self):
        centers = np.linspace(-1., 1., 5)[:, None]
        queries = np.asarray([[-.75], [-.25], [.25], [.75]])
        truth = np.sin(queries)
        rbf = np.stack([local_prediction(centers, np.sin(centers), q, neighbors=5, ridge=1e-6)[0] for q in queries])
        nn = np.stack([local_prediction(centers, np.sin(centers), q, method="nearest")[0] for q in queries])
        self.assertLess(np.mean((rbf-truth)**2), np.mean((nn-truth)**2))

    def test_duplicate_contexts_are_regularized(self):
        pred, _ = local_prediction(np.zeros((4, 2)), np.ones((4, 10, 6)), np.zeros(2), ridge=.01)
        self.assertTrue(np.isfinite(pred).all())
        np.testing.assert_allclose(pred, 1., atol=.003)

    def test_support_excludes_entire_own_trajectory(self):
        radius = support_radius(np.asarray([[0.], [.001], [10.], [10.001]]), np.asarray([0, 0, 1, 1]))
        self.assertGreater(radius, 9.)

    def test_unknown_instruction_fallback_and_gripper(self):
        rng = np.random.default_rng(3)
        features = rng.normal(size=(12, 4096)).astype(np.float32)
        states = rng.normal(size=(12, 8)).astype(np.float32)
        encoder = fit_encoder(features, states, rank=4)
        keys = encode(encoder, features, states)
        bank = {**encoder, "keys": keys, "residuals": np.full((12, 10, 6), .1), "support_radius": 3.}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            file = root / "task-00-weight-1.npz"
            np.savez(file, **bank)
            config = {"method": "rbf", "state_weight": 1., "neighbors": 8,
                      "bandwidth": 1., "ridge": .01, "alpha": .5, "clip": .25}
            (root / "manifest.json").write_text(json.dumps({"selected": {"rbf": config},
                "prompts": {"0": "grab the cup"}, "files": {file.name: hashlib.sha256(file.read_bytes()).hexdigest()}}))
            memory = RBFMemory(root)
            base = rng.normal(size=(50, 7)).astype(np.float32)
            original = base.copy()
            result, meta = memory.apply(base, features[0], states[0], "unseen task")
            np.testing.assert_array_equal(result, base)
            self.assertEqual(meta["gate"], 0.)
            result, meta = memory.apply(base, features[0], states[0], "grab the cup")
            np.testing.assert_array_equal(result[:, 6], base[:, 6])
            np.testing.assert_array_equal(result[10:], base[10:])
            np.testing.assert_array_equal(base, original)
            self.assertGreater(meta["correction_norm"], 0.)
            result, meta = memory.apply(base, features[0], states[0] + 1000, "grab the cup")
            np.testing.assert_array_equal(result, base)
            self.assertEqual(meta["gate"], 0.)


if __name__ == "__main__":
    unittest.main(verbosity=2)
