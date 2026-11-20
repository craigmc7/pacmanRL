"""Grid observation (grid_obs.py) and PacmanEnv(obs_mode='grid')."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
from gymnasium.utils.env_checker import check_env  # noqa: E402

import grid_obs  # noqa: E402
from curriculum import STAGES, make_env  # noqa: E402
from grid_obs import (CH_WALL, CH_PELLET, CH_POWER_PELLET, CH_PACMAN, CH_DANGER,  # noqa: E402
                      CH_FRIGHTENED, CH_EATEN, CH_POWER_LEFT, CH_LIVES, CH_HEADING, GRID_SHAPE)
from ghosts import VALID_PATH  # noqa: E402


def random_grids(env, seed, max_steps=300):
    """Random legal agent; yields the grid after reset and after each step."""
    rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed)
    yield obs
    for _ in range(max_steps):
        obs, _, term, trunc, _ = env.step(int(rng.choice(np.flatnonzero(env.action_masks()))))
        yield obs
        if term or trunc:
            return


class GridShapeTests(unittest.TestCase):
    def test_shape_dtype_range_every_stage(self):
        for stage in STAGES:
            env = make_env(stage, obs_mode="grid")
            self.assertEqual(env.observation_space.shape, GRID_SHAPE)
            self.assertEqual(GRID_SHAPE, (10, 31, 28))
            for obs in random_grids(env, 3):
                self.assertEqual(obs.shape, GRID_SHAPE, stage)
                self.assertEqual(obs.dtype, np.float32)
                self.assertTrue(env.observation_space.contains(obs), stage)

    def test_check_env_every_stage(self):
        for stage in STAGES:
            check_env(make_env(stage, obs_mode="grid"), skip_render_check=True)

    def test_same_seed_same_grids(self):
        for stage in STAGES:
            a = list(random_grids(make_env(stage, obs_mode="grid"), 11, 60))
            b = list(random_grids(make_env(stage, obs_mode="grid"), 11, 60))
            self.assertEqual(len(a), len(b))
            for x, y in zip(a, b):
                np.testing.assert_array_equal(x, y)

    def test_bad_mode_rejected(self):
        with self.assertRaises(ValueError):
            make_env("full_game", obs_mode="pixels")


class StartStateTests(unittest.TestCase):
    def setUp(self):
        self.env = make_env("full_game", obs_mode="grid")
        self.obs, self.info = self.env.reset(seed=1)

    def test_pacman_plane(self):
        plane = self.obs[CH_PACMAN]
        self.assertEqual(plane.sum(), 1.0)
        self.assertEqual(plane[23, 14], 1.0)

    def test_counts_match_game(self):
        g = self.env.game
        walls = sum(code not in VALID_PATH for row in g.level for code in row)
        powers = sum(code == 8 for row in g.level for code in row)
        self.assertEqual(self.obs[CH_WALL].sum(), walls)
        self.assertEqual(self.obs[CH_POWER_PELLET].sum(), powers)
        self.assertGreater(powers, 0)
        self.assertEqual(self.obs[CH_PELLET].sum(), g.pellets_left - powers)
        # no tile is both wall and pellet
        self.assertEqual((self.obs[CH_WALL] * (self.obs[CH_PELLET] + self.obs[CH_POWER_PELLET])).sum(), 0)

    def test_ghosts_and_scalars_at_start(self):
        # 4 ghosts start in/near the cage; they may share a tile, so 1..4 marked tiles
        self.assertTrue(1 <= self.obs[CH_DANGER].sum() <= 4)
        self.assertEqual(self.obs[CH_FRIGHTENED].sum() + self.obs[CH_EATEN].sum(), 0.0)
        self.assertTrue((self.obs[CH_POWER_LEFT] == 0).all())
        self.assertTrue((self.obs[CH_LIVES] == 1.0).all())
        self.assertTrue((self.obs[CH_HEADING] == self.env.game.player.direction / 3.0).all())

    def test_ghost_planes_follow_ghost_state(self):
        g = self.env.game
        g.ghosts[0].dead = True
        g.ghosts[1].dead = False
        g.ghosts[1].box = False
        g.power, g.powertimer = True, 475
        grid = grid_obs.build_grid(g, 1)
        self.assertEqual(grid[CH_EATEN].sum(), 1.0)
        # every ghost lands in exactly one of the three planes (caged ones count as dangerous)
        self.assertEqual(grid[CH_DANGER:CH_EATEN + 1].sum(), 4.0 - sum(
            (t.x, t.y) == (u.x, u.y) for i, t in enumerate(g.ghosts) for u in g.ghosts[:i]))
        self.assertAlmostEqual(float(grid[CH_POWER_LEFT][0, 0]), 0.5, places=5)


class AbsentGhostAndTargetTests(unittest.TestCase):
    def test_no_ghosts_empty_ghost_planes(self):
        for stage in ("reach_target", "clear_pellets"):
            for obs in random_grids(make_env(stage, obs_mode="grid"), 5, 40):
                self.assertEqual(obs[CH_DANGER:CH_EATEN + 1].sum(), 0.0)

    def test_reach_target_single_pellet_is_target(self):
        seen = set()
        for seed in range(6):
            env = make_env("reach_target", obs_mode="grid")
            obs, info = env.reset(seed=seed)
            plane = obs[CH_PELLET]
            self.assertEqual(plane.sum(), 1.0)
            col, row = info["target"]
            self.assertEqual(plane[row, col], 1.0)
            self.assertEqual(obs[CH_POWER_PELLET].sum(), 0.0)
            seen.add((col, row))
        self.assertGreater(len(seen), 1)


class VectorModeUntouchedTests(unittest.TestCase):
    def test_default_is_vector_and_info_matches_grid_mode(self):
        v, g = make_env("one_ghost"), make_env("one_ghost", obs_mode="grid")
        self.assertEqual(v.obs_mode, "vector")
        self.assertEqual(g.obs_mode, "grid")
        self.assertEqual(v.observation_space.shape, (60,))
        v.reset(seed=4)
        g.reset(seed=4)
        rng = np.random.default_rng(4)
        for _ in range(80):
            a = int(rng.choice(np.flatnonzero(v.action_masks())))
            np.testing.assert_array_equal(v.action_masks(), g.action_masks())
            ov, rv, tv, uv, iv = v.step(a)
            og, rg, tg, ug, ig = g.step(a)
            self.assertEqual((rv, tv, uv, iv), (rg, tg, ug, ig))
            if tv or uv:
                break


if __name__ == "__main__":
    unittest.main()
