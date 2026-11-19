"""Tests for features.py (the observation). No pygame, no window."""
import copy
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

from board import boards  # noqa: E402
from features import OBS_SIZE, build_observation, nearest_pellet  # noqa: E402
from game import Game  # noqa: E402
from pacman_env import PacmanEnv  # noqa: E402

# Slices of the 60-float layout.
POS, DIR, OFF, OPEN, PEL, GHOSTS, POWER, LEFT_, LIVES = 0, 2, 6, 8, 12, 17, 57, 58, 59


def maze(rows):
    """Small maze from strings: '#' wall (1), '.' pellet (7), ' ' empty (0), 'G' gate (9).
    Padded to the real 28x31 size with walls so tile helpers work."""
    code = {"#": 1, ".": 7, " ": 0, "G": 9, "o": 8}
    grid = [[1] * 28 for _ in range(31)]
    for r, line in enumerate(rows):
        for c, ch in enumerate(line):
            grid[r + 1][c + 1] = code[ch]
    return grid


class NearestPelletTest(unittest.TestCase):
    def test_first_step_and_distance(self):
        g = maze(["    ."])
        self.assertEqual(nearest_pellet(g, (1, 1)), (0, 4))
        self.assertEqual(nearest_pellet(g, (3, 1)), (0, 2))
        self.assertEqual(nearest_pellet(g, (5, 1)), (None, 0))   # standing on it

    def test_picks_nearer_pellet_and_power_pellet_counts(self):
        g = maze([".   o"])
        self.assertEqual(nearest_pellet(g, (2, 1)), (1, 1))      # '.' one tile left
        self.assertEqual(nearest_pellet(g, (4, 1)), (0, 1))      # 'o' one tile right

    def test_none_left(self):
        self.assertEqual(nearest_pellet(maze(["    ", "    "]), (1, 1)), (None, None))

    def test_walls_and_gate_block(self):
        g = maze([" #.",
                  " G.",
                  "   "])
        # Wall to the right, gate below-right are not walkable: round via row 3 = 5 moves.
        self.assertEqual(nearest_pellet(g, (1, 1)), (3, 5))

    def test_does_not_modify_level(self):
        g = maze([" #.", " G.", "   "])
        before = copy.deepcopy(g)
        nearest_pellet(g, (1, 1))
        self.assertEqual(g, before)


class ObservationTest(unittest.TestCase):
    def setUp(self):
        self.game = Game(boards, seed=1)
        self.n = self.game.pellets_left

    def test_start_state(self):
        o = build_observation(self.game, self.n)
        self.assertEqual(o.shape, (OBS_SIZE,))
        self.assertEqual(o.dtype, np.float32)
        self.assertEqual(o.shape, (60,))
        np.testing.assert_allclose(o[POS:POS + 2], [14 / 27, 23 / 30], rtol=1e-6)
        self.assertEqual(list(o[DIR:DIR + 4]), [1, 0, 0, 0])          # heading right
        self.assertEqual(list(o[OFF:OFF + 2]), [0.0, 0.0])            # centred in the tile
        self.assertEqual(o[POWER], 0.0)
        self.assertEqual(o[LEFT_], 1.0)
        self.assertEqual(o[LIVES], 1.0)

    def test_open_flags_match_board(self):
        o = build_observation(self.game, self.n)
        # Start tile (14, 23): row 23 is a corridor, so left and right are open.
        self.assertEqual(o[OPEN], 1.0)
        self.assertEqual(o[OPEN + 1], 1.0)

    def test_offset_values(self):
        g = self.game
        g.player.x += 2                    # centre 2 px right of the tile centre
        self.assertAlmostEqual(build_observation(g, self.n)[OFF], 2 / 13, places=6)
        g.player.x -= 4
        self.assertAlmostEqual(build_observation(g, self.n)[OFF], -2 / 13, places=6)
        g.player.x += 2
        g.player.y += 4
        self.assertAlmostEqual(build_observation(g, self.n)[OFF + 1], 4 / 12, places=6)

    def test_no_pellets_left(self):
        g = self.game
        g.level = maze(["    "])
        g.player.x, g.player.y = 26, 24
        g.pellets_left = 0
        o = build_observation(g, self.n)
        self.assertEqual(list(o[PEL:PEL + 5]), [0, 0, 0, 0, 1.0])
        self.assertEqual(o[LEFT_], 0.0)

    def test_ghost_states(self):
        g = self.game
        states = lambda: [list(build_observation(g, self.n)[GHOSTS + 10 * i + 6:GHOSTS + 10 * i + 10])
                          for i in range(4)]
        # Fresh game: ghost 0 at (338,264) is outside the cage (normal); ghosts 1-3 inside.
        self.assertEqual(states()[0], [0, 0, 0, 1])
        self.assertEqual(states()[1], [0, 1, 0, 0])
        g.power = True
        self.assertEqual(states()[0], [0, 0, 1, 0])      # frightened
        g.ghosts[0].box = True
        self.assertEqual(states()[0], [0, 0, 0, 1])      # revived: dangerous again
        g.ghosts[0].dead = True
        self.assertEqual(states()[0], [1, 0, 0, 0])      # eaten wins over everything
        g.ghosts[0].direction = 7                        # odd direction: all zeros, no crash
        o = build_observation(g, self.n)
        self.assertEqual(list(o[GHOSTS + 2:GHOSTS + 6]), [0, 0, 0, 0])

    def test_power_remaining(self):
        g = self.game
        g.power, g.powertimer = True, 475
        self.assertAlmostEqual(build_observation(g, self.n)[POWER], 0.5, places=6)

    def test_does_not_mutate_game(self):
        g = self.game
        for _ in range(50):
            g.tick((0,))
        level = copy.deepcopy(g.level)
        state = (g.player.__dict__.copy(), [gh.__dict__.copy() for gh in g.ghosts],
                 g.score, g.lives, g.power, g.powertimer, g.rng.getstate())
        build_observation(g, self.n)
        self.assertEqual(level, g.level)
        self.assertEqual(state, (g.player.__dict__, [gh.__dict__ for gh in g.ghosts],
                                 g.score, g.lives, g.power, g.powertimer, g.rng.getstate()))

    def test_range_and_one_hots_over_random_run(self):
        env = PacmanEnv(frame_skip=4, seed=3)
        env.reset(seed=3)
        rng = random.Random(3)
        for _ in range(1000):             # 4000 game frames
            o, _, term, trunc, _ = env.step(rng.randrange(4))
            self.assertEqual(o.shape, (60,))
            self.assertEqual(o.dtype, np.float32)
            self.assertTrue(np.all(np.isfinite(o)))
            self.assertTrue(np.all(o >= -1.0) and np.all(o <= 1.0))
            self.assertEqual(o[DIR:DIR + 4].sum(), 1.0)
            self.assertIn(o[PEL:PEL + 4].sum(), (0.0, 1.0))
            for i in range(4):
                base = GHOSTS + 10 * i
                self.assertEqual(o[base + 2:base + 6].sum(), 1.0)
                self.assertEqual(o[base + 6:base + 10].sum(), 1.0)
            if term or trunc:
                env.reset()

    def test_same_state_same_observation_for_any_frame_skip(self):
        # The observation reads only the game state, so an env at frame_skip 1 driven to the
        # same state frame by frame (press on the first frame, then 3 idle) must match.
        env4 = PacmanEnv(frame_skip=4)
        env1 = PacmanEnv(frame_skip=1)
        env4.reset(seed=11)
        env1.reset(seed=11)
        for action in (1, 2, 0, 3, 0, 1, 2, 2) * 5:
            o4, *_ = env4.step(action)
            env1.game.tick((action,))
            for _ in range(3):
                env1.game.tick(())
            np.testing.assert_array_equal(o4, env1.observe())


if __name__ == "__main__":
    unittest.main()
