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

    def test_life_lost_override_scaled_and_training_only(self):
        s = train.scaled_rewards(0.1, {"life_lost": -50})
        self.assertAlmostEqual(s["life_lost"], -5.0)
        for k in REWARDS:
            if k != "life_lost":
                self.assertAlmostEqual(s[k], REWARDS[k] * 0.1)
        self.assertEqual(train.scaled_rewards(0.1), {k: v * 0.1 for k, v in REWARDS.items()})
        # training env carries the override; the real REWARDS (used by eval) is untouched
        env = train.make_vec_env("reach_target", 1, 0, 0.1, reward_overrides={"life_lost": -50})
        self.assertAlmostEqual(env.envs[0].unwrapped.rewards["life_lost"], -5.0)
        self.assertEqual(REWARDS["life_lost"], -10)
        # eval path builds plain stage envs (no override)
        plain = train.curriculum.make_env("reach_target", seed=0)
        self.assertEqual(plain.unwrapped.rewards["life_lost"], -10)
        # flag is parsed and recorded in config via vars(args)
        a = train.parse_args(["--stage", "reach_target", "--out", "x", "--life-lost-reward", "-50"])
        self.assertEqual(vars(a)["life_lost_reward"], -50.0)
        self.assertIsNone(train.parse_args(["--stage", "reach_target", "--out", "x"]).life_lost_reward)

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
            self.assertEqual(rows[0][:5], ["timesteps", "mean_return", "win_rate",
                                           "pellet_fraction", "mean_frames"])   # old columns first
            self.assertIn("sampled_mean_return", rows[0])
            self.assertIn("stall_frac_sampled", rows[0])
            self.assertTrue(all(len(r) == len(train.CURVE_FIELDS) for r in rows))
            self.assertGreaterEqual(len(rows), 2)
            for col in ("game_over_det", "game_over_sampled"):
                i = rows[0].index(col)
                for r in rows[1:]:
                    self.assertTrue(0.0 <= float(r[i]) <= 1.0, (col, r[i]))
            with open(os.path.join(out, "config.json")) as f:
                self.assertEqual(json.load(f)["stage"], "reach_target")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                train.main(["--load-and-eval", os.path.join(out, "model.zip"),
                            "--stage", "reach_target", "--episodes", "3"])
            self.assertIn("mean_return", buf.getvalue())
            self.assertIn("deterministic", buf.getvalue())
            self.assertIn("sampled", buf.getvalue())
            self.assertIn("stall_frac", buf.getvalue())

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


class TorchThreadsTest(unittest.TestCase):
    def test_flag_parses_and_applies(self):
        self.assertIsNone(train.parse_args(["--stage", "reach_target", "--out", "x"]).torch_threads)
        args = train.parse_args(["--stage", "reach_target", "--out", "x", "--torch-threads", "1"])
        self.assertEqual(args.torch_threads, 1)
        before = torch.get_num_threads()
        try:
            train.apply_torch_threads(None)                  # None: leave torch alone
            self.assertEqual(torch.get_num_threads(), before)
            train.apply_torch_threads(args.torch_threads)
            self.assertEqual(torch.get_num_threads(), 1)
        finally:
            torch.set_num_threads(before)


class StubModel:
    """predict() like sb3's: first legal action when deterministic, a torch-RNG draw otherwise."""
    def predict(self, obs, action_masks=None, deterministic=True):
        legal = np.flatnonzero(action_masks)
        if deterministic:
            return legal[0], None
        return legal[int(torch.randint(len(legal), (1,)))], None


class TestSampledEval(unittest.TestCase):
    def test_sampled_differs_is_reproducible_and_keeps_rng(self):
        m = StubModel()
        det = train.eval_model(m, "clear_pellets", 1, max_frames=600)
        torch.manual_seed(7)
        before = torch.get_rng_state()
        samp = train.eval_model(m, "clear_pellets", 1, max_frames=600, deterministic=False)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))   # training RNG untouched
        torch.manual_seed(99)
        again = train.eval_model(m, "clear_pellets", 1, max_frames=600, deterministic=False)
        self.assertEqual(samp, again)                                  # fixed seed: reproducible
        self.assertNotEqual(det, samp)

    def test_model_agent_default_is_deterministic(self):
        self.assertTrue(train.ModelAgent(StubModel()).deterministic)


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

    def test_eval_stage_recorded_and_used_by_load_and_eval(self):
        # Default: eval stage = training stage. Explicit --eval-stage is recorded and then used
        # by --load-and-eval; an explicit --stage still overrides; old config.json (no key) works.
        self.assertEqual(train.parse_args(["--stage", "reach_target", "--out", "x"]).eval_stage,
                         "reach_target")
        with tempfile.TemporaryDirectory() as a:
            self._train(["--stage", "clear_pellets_varied", "--eval-stage", "reach_target",
                         "--timesteps", "512", "--out", a])
            with open(os.path.join(a, "config.json")) as f:
                cfg = json.load(f)
            self.assertEqual((cfg["stage"], cfg["eval_stage"]), ("clear_pellets_varied", "reach_target"))
            model = os.path.join(a, "model.zip")
            seen = []
            real = train.eval_model
            train.eval_model = lambda m, stage, *a, **k: seen.append(stage) or {"x": 0.0}
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    train.main(["--load-and-eval", model])
                    train.main(["--load-and-eval", model, "--stage", "clear_pellets"])
                    del cfg["eval_stage"]                                  # an old config.json
                    with open(os.path.join(a, "config.json"), "w") as f:
                        json.dump(cfg, f)
                    train.main(["--load-and-eval", model])
            finally:
                train.eval_model = real
            self.assertEqual(seen, ["reach_target"] * 2 + ["clear_pellets"] * 2
                             + ["clear_pellets_varied"] * 2)

    def test_resume_obs_mismatch_exits_with_error(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            self._train(["--stage", "reach_target", "--timesteps", "512", "--out", a])
            with self.assertRaises(SystemExit) as cm:
                train.main(["--stage", "clear_pellets", "--obs", "grid", "--out", b,
                            "--resume", os.path.join(a, "model.zip")] + self.BASE)
            self.assertIn("cannot resume", str(cm.exception.code))
            self.assertFalse(os.path.exists(os.path.join(b, "config.json")))


class TestMix(unittest.TestCase):
    ARGS = ["--stage", "one_ghost_no_power_varied", "--out", "x"]

    @staticmethod
    def _split(env):
        """(config, max_frames) of every env in the vector env."""
        return [(e.unwrapped.game.config, e.unwrapped.max_frames) for e in env.envs]

    def test_env_split_and_max_frames_per_stage(self):
        stages = train.curriculum.STAGES
        main, mix = stages["one_ghost_no_power_varied"], stages["corridor_drill"]
        env = train.make_vec_env("one_ghost_no_power_varied", 5, 0, 0.1, mix_stage="corridor_drill",
                                 mix_envs=2)
        self.assertEqual(self._split(env), [main] * 3 + [mix] * 2)
        # same reward scaling and obs mode for both stages
        for e in env.envs:
            self.assertEqual(e.unwrapped.rewards, train.scaled_rewards(0.1))
        self.assertEqual(len({e.observation_space.shape for e in env.envs}), 1)
        # distinct seed per env
        self.assertEqual([e.unwrapped._initial_seed for e in env.envs], [0, 1, 2, 3, 4])
        # --max-frames changes --stage only
        env = train.make_vec_env("one_ghost_no_power_varied", 4, 0, 0.1, max_frames=900,
                                 mix_stage="corridor_drill", mix_envs=2)
        self.assertEqual([m for _, m in self._split(env)], [900, 900, mix[1], mix[1]])

    def test_no_flags_unchanged(self):
        a = train.parse_args(self.ARGS)
        self.assertEqual((a.mix_stage, a.mix_envs, a.extra_eval), (None, None, None))
        env = train.make_vec_env(a.stage, 3, 0, 0.1)
        self.assertEqual(self._split(env), [train.curriculum.STAGES[a.stage]] * 3)

    def test_flags_parse_and_default_k(self):
        a = train.parse_args(self.ARGS + ["--mix-stage", "corridor_drill", "--n-envs", "7",
                                          "--extra-eval", "corridor_drill_test",
                                          "--extra-eval", "clear_pellets"])
        self.assertEqual(a.mix_envs, 3)
        self.assertEqual(a.extra_eval, ["corridor_drill_test", "clear_pellets"])

    def test_invalid_k_rejected(self):
        mix = ["--mix-stage", "corridor_drill", "--n-envs", "4"]
        bad = [mix + ["--mix-envs", k] for k in ("0", "-1", "4", "5")]
        bad.append(["--mix-stage", "corridor_drill", "--n-envs", "1"])    # default K would be 0
        bad.append(["--mix-envs", "2"])                                    # K without a mix stage
        for extra in bad:
            with self.assertRaises(SystemExit, msg=extra), contextlib.redirect_stderr(io.StringIO()):
                train.parse_args(self.ARGS + extra)

    def test_mixed_smoke_train_resume_and_extra_curve(self):
        base = ["--stage", "one_ghost_no_power_varied", "--mix-stage", "corridor_drill",
                "--eval-stage", "reach_target", "--extra-eval", "corridor_drill_test",
                "--timesteps", "512", "--n-envs", "2", "--eval-every", "256", "--eval-episodes", "1",
                "--n-steps", "128", "--batch-size", "64"]
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            with contextlib.redirect_stdout(io.StringIO()):
                train.main(base + ["--out", a])
                # resume with mixing, twice into the same dir: the header is written only once
                resume = base + ["--out", b, "--resume", os.path.join(a, "model.zip")]
                train.main(resume)
                train.main(resume)
            with open(os.path.join(a, "config.json")) as f:
                cfg = json.load(f)
            self.assertEqual((cfg["mix_stage"], cfg["mix_envs"], cfg["extra_eval"]),
                             ("corridor_drill", 1, ["corridor_drill_test"]))
            for out, points in ((a, 2), (b, 4)):
                with open(os.path.join(out, "extra_curve.csv")) as f:
                    rows = list(csv.reader(f))
                self.assertEqual(rows[0], train.EXTRA_FIELDS)
                self.assertEqual(len(rows), 1 + points)
                for r in rows[1:]:
                    self.assertEqual(len(r), len(train.EXTRA_FIELDS))
                    self.assertEqual(r[1], "corridor_drill_test")
                self.assertTrue(os.path.exists(os.path.join(out, "best.zip")))

    def test_extra_eval_changes_neither_rng_nor_main_results(self):
        def run(out, extra):
            cb = train.EvalCallback(out, "reach_target", 1, 1, 600, extra_stages=extra)
            cb.model = StubModel()
            cb.model.save = lambda path: None
            cb._on_training_start()
            torch.manual_seed(7)
            with contextlib.redirect_stdout(io.StringIO()):
                cb.run_eval()
                cb.run_eval()
            with open(os.path.join(out, "curve.csv")) as f:
                return torch.get_rng_state(), f.read(), cb.best

        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            plain = run(a, ())
            extra = run(b, ["corridor_drill_test"])
            self.assertTrue(torch.equal(plain[0], extra[0]))
            self.assertEqual(plain[1:], extra[1:])
            self.assertFalse(os.path.exists(os.path.join(a, "extra_curve.csv")))
            self.assertTrue(os.path.exists(os.path.join(b, "extra_curve.csv")))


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
