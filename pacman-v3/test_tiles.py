"""Tests for tiles.py. Run from the repo root:

    python pacman-v3/test_tiles.py

Plain unittest, so there is nothing to install.
"""
import unittest

from board import boards
from tiles import (
    RIGHT, LEFT, UP, DOWN, TILE_W, TILE_H, COLS,
    true_tile, aligned_pixel, next_decision_tile, neighbour, is_open, can_turn,
)

# Same list pacmanGame.py uses for "tiles Pac-Man can walk on".
WALKABLE = [0, 7, 8, '*']


class TrueTile(unittest.TestCase):
    def test_spawn_position(self):
        # pacmanGame.py starts Pac-Man at (355, 552). His centre is (368, 564),
        # which falls in column 368//26 = 14 and row 564//24 = 23.
        self.assertEqual(true_tile(355, 552), (14, 23))

    def test_aligned_pixel_round_trips(self):
        for col in range(COLS):
            for row in range(31):
                px, py = aligned_pixel(col, row)
                self.assertEqual(true_tile(px, py), (col, row))

    def test_tile_changes_halfway_between_centres(self):
        # Moving right from the centre of column 14 (x=364) the centre point
        # leaves column 14 once x + 13 reaches 390, i.e. at x = 377.
        self.assertEqual(true_tile(376, 552)[0], 14)
        self.assertEqual(true_tile(377, 552)[0], 15)


class NextDecisionTile(unittest.TestCase):
    # Column 14 is aligned at x=364, row 23 is aligned at y=552.
    def test_right(self):
        self.assertEqual(next_decision_tile(360, 552, RIGHT), (14, 23))  # not there yet
        self.assertEqual(next_decision_tile(364, 552, RIGHT), (14, 23))  # exactly on it
        self.assertEqual(next_decision_tile(366, 552, RIGHT), (15, 23))  # just passed it

    def test_left(self):
        self.assertEqual(next_decision_tile(368, 552, LEFT), (14, 23))
        self.assertEqual(next_decision_tile(364, 552, LEFT), (14, 23))
        self.assertEqual(next_decision_tile(362, 552, LEFT), (13, 23))

    def test_down(self):
        self.assertEqual(next_decision_tile(364, 548, DOWN), (14, 23))
        self.assertEqual(next_decision_tile(364, 552, DOWN), (14, 23))
        self.assertEqual(next_decision_tile(364, 554, DOWN), (14, 24))

    def test_up(self):
        self.assertEqual(next_decision_tile(364, 556, UP), (14, 23))
        self.assertEqual(next_decision_tile(364, 552, UP), (14, 23))
        self.assertEqual(next_decision_tile(364, 550, UP), (14, 22))

    def test_every_frame_of_a_rightward_run_picks_the_next_centre(self):
        # Walk right 2 px at a time through one whole tile and check the
        # decision tile only ever changes once, exactly when we pass the centre.
        seen = []
        for px in range(364 - 26, 364 + 27, 2):
            seen.append(next_decision_tile(px, 552, RIGHT))
        changes = sum(1 for a, b in zip(seen, seen[1:]) if a != b)
        # Two changes: crossing the centre of col 13 and crossing the centre of col 14.
        self.assertEqual(changes, 2)


class OpenTiles(unittest.TestCase):
    def test_walls_are_not_open(self):
        self.assertFalse(is_open(boards, WALKABLE, (0, 0)))      # corner curve
        self.assertFalse(is_open(boards, WALKABLE, (14, 22)))    # wall above the spawn corridor

    def test_spawn_corridor_is_a_straight_line(self):
        # Tile (14,23): walls above and below, open left and right.
        t = (14, 23)
        self.assertTrue(can_turn(boards, WALKABLE, t, LEFT))
        self.assertTrue(can_turn(boards, WALKABLE, t, RIGHT))
        self.assertFalse(can_turn(boards, WALKABLE, t, UP))
        self.assertFalse(can_turn(boards, WALKABLE, t, DOWN))

    def test_a_real_junction(self):
        # Tile (12,23): you can go up (12,22 is a pellet), not down (wall).
        t = (12, 23)
        self.assertTrue(can_turn(boards, WALKABLE, t, UP))
        self.assertFalse(can_turn(boards, WALKABLE, t, DOWN))

    def test_neighbour_wraps_columns_only(self):
        self.assertEqual(neighbour((0, 14), LEFT), (COLS - 1, 14))
        self.assertEqual(neighbour((COLS - 1, 14), RIGHT), (0, 14))
        self.assertEqual(neighbour((5, 5), UP), (5, 4))


class MatchesExistingGameLogic(unittest.TestCase):
    """The helpers must agree with pacmanGame.check_position, the logic that is
    in the game today, wherever that logic is well defined: at aligned
    positions. This is our evidence that wiring the helpers in later does not
    change which turns are legal."""

    @staticmethod
    def old_check_position(playerx, playery):
        # Copied from pacmanGame.check_position, with the global center_x /
        # center_y expanded using the formulas from the main loop.
        tile_height = TILE_H
        tile_width = TILE_W
        center_x = playerx + 13
        center_y = playery + 12
        up = boards[((playery + 23) // tile_height) - 1][center_x // tile_width]
        down = boards[(playery // tile_height) + 1][center_x // tile_width]
        right = boards[center_y // tile_height][(playerx // tile_width) + 1]
        left = boards[center_y // tile_height][((playerx + 24) // tile_width) - 1]
        return {
            RIGHT: right in WALKABLE,
            LEFT: left in WALKABLE,
            UP: up in WALKABLE,
            DOWN: down in WALKABLE,
        }

    def test_same_answers_on_every_walkable_aligned_tile(self):
        checked = 0
        # Skip the outermost columns/rows: the old code indexes off the edge
        # there (IndexError / negative wrap-around), so it is not a reference.
        for row in range(1, 30):
            for col in range(1, COLS - 1):
                tile = (col, row)
                if not is_open(boards, WALKABLE, tile):
                    continue
                px, py = aligned_pixel(col, row)
                old = self.old_check_position(px, py)
                for d in (RIGHT, LEFT, UP, DOWN):
                    self.assertEqual(
                        can_turn(boards, WALKABLE, tile, d), old[d],
                        f"tile {tile} direction {d}",
                    )
                checked += 1
        self.assertGreater(checked, 200)  # sanity: we really compared many tiles


if __name__ == "__main__":
    unittest.main(verbosity=2)
