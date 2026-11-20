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


class TestResume(unittest.TestCase):
    BASE = ["--n-envs", "2", "--eval-every", "512", "--eval-episodes", "1",
            "--n-steps", "256", "--batch-size", "64"]

    def _train(self, argv):
        with contextlib.redirect_stdout(io.StringIO()):
            train.train(train.parse_args(argv + self.BASE))

    def test_resume_grid_model_onto_another_stage(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            self._train(["--stage", "reach_target", "--obs", "grid", "--timesteps", "2048", "--out", a])
            src = os.path.join(a, "model.zip")
            # --obs omitted: taken from config.json beside the model.
            args = train.parse_args(["--stage", "clear_pellets", "--timesteps", "1024", "--out", b,
                                     "--resume", src, "--ent-coef", "0.05"] + self.BASE)
            self.assertEqual(args.obs, "grid")
            env = train.make_vec_env("clear_pellets", 2, 0, args.reward_scale, obs="grid")
            loaded = train.load_for_resume(args, env)
            ref = train.MaskablePPO.load(src, device="cpu")
            for (n, p1), p2 in zip(loaded.policy.state_dict().items(), ref.policy.state_dict().values()):
                self.assertTrue(torch.equal(p1, p2), n)
            self.assertAlmostEqual(loaded.ent_coef, 0.05)             # explicit flag overrides
            self.assertAlmostEqual(loaded.learning_rate, ref.learning_rate)  # unset: from the file
            with contextlib.redirect_stdout(io.StringIO()):
                train.train(args)
            for name in ("model.zip", "curve.csv", "config.json"):
                self.assertTrue(os.path.exists(os.path.join(b, name)), name)
            with open(os.path.join(b, "config.json")) as f:
                cfg = json.load(f)
            self.assertEqual(cfg["resumed_from"], src)
            with open(os.path.join(b, "curve.csv")) as f:
                rows = list(csv.reader(f))
            self.assertEqual(int(rows[1][0]), 512)    # counts from 0 in the new run

    def test_resume_obs_mismatch_exits_with_error(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            self._train(["--stage", "reach_target", "--timesteps", "512", "--out", a])
            with self.assertRaises(SystemExit) as cm:
                train.main(["--stage", "clear_pellets", "--obs", "grid", "--out", b,
                            "--resume", os.path.join(a, "model.zip")] + self.BASE)
            self.assertIn("cannot resume", str(cm.exception.code))
            self.assertFalse(os.path.exists(os.path.join(b, "config.json")))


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
