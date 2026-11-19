"""Tests for pacman_env.py (slice 1: skeleton). No pygame, no window."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

from board import boards  # noqa: E402
from game import Game  # noqa: E402
from pacman_env import PacmanEnv  # noqa: E402


def snapshot(game):
    p = game.player
    return (p.x, p.y, p.direction, game.score, game.lives,
            tuple((g.x, g.y) for g in game.ghosts))


class PacmanEnvTest(unittest.TestCase):
    def test_frame_skip_validation(self):
        for bad in (0, -1):
            with self.assertRaises(ValueError):
                PacmanEnv(frame_skip=bad)

    def test_spaces_and_reset(self):
        env = PacmanEnv()
        obs, info = env.reset(seed=0)
        self.assertEqual(obs.shape, (64,))
        self.assertEqual(obs.dtype, np.float32)
        self.assertTrue(env.observation_space.contains(obs))
        self.assertEqual(env.action_space.n, 4)
        self.assertEqual(info["frames"], 0)

    def test_step_advances_exactly_frame_skip_frames(self):
        for skip in (1, 4, 7):
            env = PacmanEnv(frame_skip=skip)
            env.reset(seed=0)
            _, _, _, _, info = env.step(0)
            self.assertEqual(info["frames"], skip)
            _, _, _, _, info = env.step(1)
            self.assertEqual(info["frames"], 2 * skip)

    def test_early_stop_on_game_over(self):
        env = PacmanEnv(frame_skip=4)
        env.reset(seed=0)
        env.game.lives = 0
        env.game.game_over = True        # tick() is a no-op now, so we must stop at once
        _, _, terminated, truncated, info = env.step(0)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info["frames"], 1)

    def test_same_seed_same_states(self):
        actions = [0, 2, 1, 3, 0, 0, 2, 1] * 10
        runs = []
        for _ in range(2):
            env = PacmanEnv(frame_skip=4)
            env.reset(seed=123)
            states = []
            for a in actions:
                env.step(a)
                states.append(snapshot(env.game))
            runs.append(states)
        self.assertEqual(runs[0], runs[1])

    def test_reset_reseeds_reproducibly(self):
        env = PacmanEnv()
        env.reset(seed=5)
        a = [env.game.rng.random() for _ in range(3)]
        env.reset(seed=5)
        self.assertEqual(a, [env.game.rng.random() for _ in range(3)])

    def test_truncation_at_max_frames(self):
        env = PacmanEnv(frame_skip=4, max_frames=8)
        env.reset(seed=0)
        _, _, terminated, truncated, _ = env.step(0)
        self.assertFalse(terminated or truncated)
        _, _, terminated, truncated, info = env.step(0)
        self.assertTrue(truncated)
        self.assertFalse(terminated)
        self.assertEqual(info["frames"], 8)

    def test_action_pressed_only_on_first_frame(self):
        env = PacmanEnv(frame_skip=4)
        env.reset(seed=9)
        ref = Game(boards)
        ref.reset(int(np.random.default_rng(9).integers(0, 2**31 - 1)))
        for action in (1, 2, 0, 3, 1):
            env.step(action)
            ref.tick((action,))
            for _ in range(3):
                ref.tick(())
            self.assertEqual(snapshot(env.game), snapshot(ref))

    def test_info_keys(self):
        env = PacmanEnv()
        env.reset(seed=0)
        _, _, _, _, info = env.step(0)
        for key in ("frames", "score", "lives", "pellets_left"):
            self.assertIn(key, info)


if __name__ == "__main__":
    unittest.main()
