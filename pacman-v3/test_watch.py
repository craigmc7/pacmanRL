"""Tests for watch.py / render.py, headless (dummy SDL drivers). Run from the repo root."""
import contextlib
import io
import os
import sys
import tempfile
import unittest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pygame  # noqa: E402

import curriculum  # noqa: E402
import render  # noqa: E402
import watch  # noqa: E402
from baselines import AGENTS  # noqa: E402
from game import Game  # noqa: E402
from board import boards  # noqa: E402


class TestWatch(unittest.TestCase):
    def test_one_episode_callback_once_per_tick(self):
        os.chdir(watch.REPO_ROOT)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            results = watch.watch("reach_target", AGENTS["greedy_pellet"], "greedy_pellet",
                                  episodes=1, fps=100000, seed=0, result_seconds=0)
        self.assertEqual(len(results), 1)
        r = results[0]
        self.assertGreater(r["frames"], 0)
        self.assertEqual(r["callbacks"], r["frames"])   # one callback per game.tick
        self.assertIn("summary", out.getvalue())

    def test_hook_does_not_change_results(self):
        def run(hook):
            env = curriculum.make_env("reach_target")
            if hook:
                env.frame_callback = lambda: None
            env.reset(seed=3)
            rng = __import__("numpy").random.default_rng(3)
            total = 0.0
            done = False
            while not done:
                _, r, term, trunc, info = env.step(AGENTS["random_legal"](None, env.action_masks(), rng))
                total += r
                done = term or trunc
            return total, info["frames"]
        self.assertEqual(run(False), run(True))

    def test_missing_model_is_a_clear_error(self):
        with self.assertRaises(SystemExit) as cm:
            watch.load_model_agent("no/such/model.zip")
        self.assertIn("not found", str(cm.exception))

    def test_grid_model_auto_obs(self):
        import train
        with tempfile.TemporaryDirectory() as out:
            targs = train.parse_args(["--stage", "reach_target", "--obs", "grid", "--timesteps", "1024",
                                      "--n-envs", "2", "--eval-every", "100000", "--out", out,
                                      "--n-steps", "256", "--batch-size", "64"])
            with contextlib.redirect_stdout(io.StringIO()):
                train.train(targs)
            model = os.path.join(out, "model.zip")
            self.assertEqual(watch.resolve_obs("auto", model), "grid")
            self.assertEqual(watch.resolve_obs("vector", model), "vector")
            self.assertEqual(watch.resolve_obs("auto", None), "vector")
            old = os.getcwd()
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    watch.main(["--stage", "reach_target", "--model", model, "--obs", "auto",
                                "--episodes", "1", "--fps", "100000", "--result-seconds", "0"])
            finally:
                os.chdir(old)
            self.assertIn("summary", buf.getvalue())


class TestRender(unittest.TestCase):
    def test_draw_one_frame(self):
        os.chdir(watch.REPO_ROOT)
        pygame.init()
        pygame.display.set_mode((10, 10))
        assets = render.Assets()
        game = Game(boards)
        size = (render.WIDTH, render.HEIGHT + render.HUD_HEIGHT)
        surf = pygame.Surface(size)
        render.draw_game(surf, assets, game, 0)
        render.draw_hud(surf, assets, ["hello"])
        self.assertEqual(surf.get_size(), size)
        lit = sum(1 for x in range(0, size[0], 4) for y in range(0, size[1], 4)
                  if surf.get_at((x, y))[:3] != (0, 0, 0))
        self.assertGreater(lit, 50)
        pygame.quit()


if __name__ == "__main__":
    unittest.main()
