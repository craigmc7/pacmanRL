"""Tests for train.py: scaled rewards and a tiny end-to-end training run."""
import contextlib
import csv
import io
import json
import os
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import train  # noqa: E402
from cnn_policy import GridCNN  # noqa: E402
from grid_obs import GRID_SHAPE  # noqa: E402
from gymnasium import spaces  # noqa: E402
from pacman_env import REWARDS  # noqa: E402


class TestTrain(unittest.TestCase):
    def test_scaled_rewards_keys_and_values(self):
        s = train.scaled_rewards(0.1)
        self.assertEqual(set(s), set(REWARDS))
        for k in REWARDS:
            self.assertAlmostEqual(s[k], REWARDS[k] * 0.1)

    def test_smoke_train_save_load_eval(self):
        with tempfile.TemporaryDirectory() as out:
            args = train.parse_args(["--stage", "reach_target", "--timesteps", "2048", "--n-envs", "2",
                                     "--eval-every", "1024", "--eval-episodes", "2", "--out", out,
                                     "--n-steps", "256", "--batch-size", "64"])
            with contextlib.redirect_stdout(io.StringIO()):
                train.train(args)
            for name in ("model.zip", "best.zip", "curve.csv", "config.json"):
                self.assertTrue(os.path.exists(os.path.join(out, name)), name)
            with open(os.path.join(out, "curve.csv")) as f:
                rows = list(csv.reader(f))
            self.assertEqual(rows[0], train.CURVE_FIELDS)
            self.assertGreaterEqual(len(rows), 2)
            with open(os.path.join(out, "config.json")) as f:
                self.assertEqual(json.load(f)["stage"], "reach_target")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                train.main(["--load-and-eval", os.path.join(out, "model.zip"),
                            "--stage", "reach_target", "--episodes", "3"])
            self.assertIn("mean_return", buf.getvalue())

    def test_grid_smoke_train_save_load_eval(self):
        with tempfile.TemporaryDirectory() as out:
            args = train.parse_args(["--stage", "reach_target", "--obs", "grid", "--timesteps", "2048",
                                     "--n-envs", "2", "--eval-every", "1024", "--eval-episodes", "2",
                                     "--out", out, "--n-steps", "256", "--batch-size", "64"])
            with contextlib.redirect_stdout(io.StringIO()):
                train.train(args)
            for name in ("model.zip", "curve.csv", "config.json"):
                self.assertTrue(os.path.exists(os.path.join(out, name)), name)
            with open(os.path.join(out, "config.json")) as f:
                self.assertEqual(json.load(f)["obs"], "grid")
            # No --stage / --obs: both come from config.json beside the model.
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                s = train.main(["--load-and-eval", os.path.join(out, "model.zip"), "--episodes", "2"])
            self.assertIn("[grid]", buf.getvalue())
            self.assertIn("mean_return", buf.getvalue())

    def test_default_obs_is_vector(self):
        self.assertEqual(train.parse_args(["--stage", "reach_target", "--out", "x"]).obs, "vector")


class TestGridCNN(unittest.TestCase):
    def test_shape_and_param_count(self):
        space = spaces.Box(0.0, 1.0, GRID_SHAPE, dtype=np.float32)
        net = GridCNN(space, 256)
        out = net(torch.zeros(3, *GRID_SHAPE))
        self.assertEqual(tuple(out.shape), (3, 256))
        n = sum(p.numel() for p in net.parameters())
        print(f"GridCNN parameters: {n}")
        self.assertTrue(500_000 < n < 2_000_000)


if __name__ == "__main__":
    unittest.main()
