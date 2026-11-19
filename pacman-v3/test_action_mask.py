"""Tests for action_mask.py and PacmanEnv.action_masks. No pygame, no window."""
import copy
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

import movement  # noqa: E402
from action_mask import legal_actions  # noqa: E402
from board import boards  # noqa: E402
from ghosts import VALID_PATH  # noqa: E402
from pacman_env import PacmanEnv  # noqa: E402
from tiles import ROWS, COLS, aligned_pixel, neighbour, true_tile  # noqa: E402

RIGHT, LEFT, UP, DOWN = 0, 1, 2, 3


def open_tiles():
    return [(c, r) for r in range(ROWS) for c in range(COLS) if boards[r][c] in VALID_PATH]


def put(game, tile, direction=RIGHT):
    p = game.player
    p.x, p.y = aligned_pixel(*tile)
    p.direction, p.queued_turn = direction, None


def mask_at(env, tile):
    put(env.game, tile)
    return legal_actions(env.game).tolist()


class MaskCases(unittest.TestCase):
    def setUp(self):
        self.env = PacmanEnv()
        self.env.reset(seed=0)

    def test_start_state(self):
        # Start tile (14, 23) is in a horizontal corridor: left/right open, up/down walls.
        self.assertEqual(self.env.action_masks().tolist(), [True, True, False, False])

    def test_corridor_corner_junction_dead_end(self):
        # (right, left, up, down)
        self.assertEqual(mask_at(self.env, (2, 1)), [True, True, False, False])    # corridor
        self.assertEqual(mask_at(self.env, (1, 2)), [False, False, True, True])    # corridor
        self.assertEqual(mask_at(self.env, (1, 1)), [True, False, False, True])    # corner
        self.assertEqual(mask_at(self.env, (6, 1)), [True, True, False, True])     # T junction
        self.assertEqual(mask_at(self.env, (6, 5)), [True, True, True, True])      # crossroads
        self.assertEqual(mask_at(self.env, (1, 14)), [True, False, False, False])  # dead end

    def test_keep_going_is_illegal_with_a_wall_ahead(self):
        # Moving RIGHT at a corner whose right is a wall: "right" must be masked out.
        put(self.env.game, (26, 14), RIGHT)
        self.assertFalse(legal_actions(self.env.game)[RIGHT])
        self.assertTrue(legal_actions(self.env.game)[LEFT])    # reversing is legal

    def test_gate_and_void_are_closed(self):
        for (c, r) in open_tiles():
            m = mask_at(self.env, (c, r))
            for d in range(4):
                nc, nr = neighbour((c, r), d)
                if 0 <= nr < ROWS and boards[nr][nc] in (9, '-'):
                    self.assertFalse(m[d], (c, r, d))

    def test_never_all_false_on_any_open_tile(self):
        tiles = open_tiles()
        self.assertGreater(len(tiles), 200)
        for t in tiles:
            self.assertTrue(any(mask_at(self.env, t)), t)

    def test_mask_ignores_direction(self):
        for d in range(4):
            put(self.env.game, (6, 1), d)
            self.assertEqual(legal_actions(self.env.game).tolist(), [True, True, False, True])

    def test_dtype_shape_and_no_mutation(self):
        g = self.env.game
        def state():
            return copy.deepcopy((vars(g.player), g.level, g.score, g.lives, g.power,
                                  [(x.x, x.y, x.direction, x.dead, x.box) for x in g.ghosts]))
        before = state()
        m = self.env.action_masks()
        self.assertEqual(m.shape, (4,))
        self.assertEqual(m.dtype, np.bool_)
        self.assertEqual(before, state())

    def test_determinism(self):
        runs = []
        for _ in range(2):
            env = PacmanEnv()
            env.reset(seed=3)
            rng = random.Random(3)
            masks = []
            for _ in range(200):
                masks.append(env.action_masks().tolist())
                _, _, term, trunc, _ = env.step(rng.randrange(4))
                if term or trunc:
                    env.reset()
            runs.append(masks)
        self.assertEqual(runs[0], runs[1])

    def test_all_false_mask_trips_the_safety_net(self):
        self.env.game.level[23][15] = 1
        self.env.game.level[23][13] = 1     # walls on both sides, corridor above/below are walls
        self.assertFalse(any(legal_actions(self.env.game)))
        with self.assertRaises(AssertionError):
            self.env.action_masks()


class MaskVsMovement(unittest.TestCase):
    def test_legal_actions_move_and_illegal_ones_do_not_enter_a_wall(self):
        env = PacmanEnv()
        env.reset(seed=0)
        checked = 0
        for tile in open_tiles():
            for d in range(4):
                env.reset(seed=0)
                g = env.game
                put(g, tile, RIGHT)
                legal = legal_actions(g)
                here = true_tile(g.player.x, g.player.y)
                _, _, _, _, info = env.step(d)
                if "life_lost" in info["events"]:
                    continue                     # a ghost happened to be there: respawned
                now = true_tile(g.player.x, g.player.y)
                if legal[d]:
                    self.assertEqual(now, neighbour(here, d), (tile, d))
                    self.assertEqual(g.player.direction, d)
                else:
                    # Illegal turn = key ignored: he never enters the wall tile and does what
                    # he would with no key (carry on RIGHT if open, else stay). Illegal REVERSE
                    # (LEFT) is not ignored by movement.press: he turns round to face the wall
                    # and stands still.
                    expect = here if d == LEFT or not legal[RIGHT] else neighbour(here, RIGHT)
                    self.assertEqual(now, expect, (tile, d))
                checked += 1
        self.assertGreater(checked, 800)

    def test_illegal_action_matches_movement_step_with_no_key(self):
        env = PacmanEnv()
        env.reset(seed=0)
        g = env.game
        put(g, (1, 1), RIGHT)                    # corner: UP and LEFT are walls
        x, y, d, q, moved = movement.step(g.player.x, g.player.y, RIGHT, None, g.level,
                                          VALID_PATH)     # what no key at all would do
        self.assertTrue(moved)
        self.assertEqual((x, y, d), (g.player.x + 2, g.player.y, RIGHT))
        _, _, _, _, info = env.step(UP)          # illegal
        self.assertEqual(info["step_frames"], 13)
        self.assertEqual(g.player.direction, RIGHT)
        self.assertIsNone(g.player.queued_turn)

    def test_illegal_action_with_wall_ahead_stays_put(self):
        env = PacmanEnv()
        env.reset(seed=0)
        g = env.game
        put(g, (26, 14), RIGHT)      # dead end: only LEFT is open and he faces a wall
        before = (g.player.x, g.player.y)
        _, _, _, _, info = env.step(UP)
        self.assertEqual(before, (g.player.x, g.player.y))
        self.assertEqual(info["step_frames"], 1)


if __name__ == "__main__":
    unittest.main()
