"""Tests for movement.py. Run from the repo root:

    python pacman-v3/test_movement.py
"""
import unittest

from board import boards
from tiles import RIGHT, LEFT, UP, DOWN, aligned_pixel
from movement import press

WALKABLE = [0, 7, 8, '*']

# Two spots on the real board that the tests keep coming back to.
#
# SPAWN ROW (row 23): a corridor with walls above and below tile (14,23), but a
# gap upward at tile (15,23). Pac-Man starts here moving right.
#   x=364 is exactly centred in column 14   (aligned)
#   x=366 is 2 px past that centre, so the next centre he reaches is column 15.
CENTRE_14 = aligned_pixel(14, 23)          # (364, 552)
JUST_PAST_14 = (CENTRE_14[0] + 2, CENTRE_14[1])

# CROSSROADS: tile (6,5) is open both upward and downward.
CROSSROADS = aligned_pixel(6, 5)           # (156, 120)


class RuleTable(unittest.TestCase):
    """One test per row of the rule table in movement.py (moving RIGHT)."""

    x, y = JUST_PAST_14                    # next decision tile is (15,23): UP open, DOWN wall

    def press(self, key, queued=None):
        return press(self.x, self.y, RIGHT, queued, key, boards, WALKABLE)

    def test_same_direction_clears_the_queue(self):
        self.assertEqual(self.press(RIGHT, queued=UP), (RIGHT, None))

    def test_same_direction_with_nothing_queued(self):
        self.assertEqual(self.press(RIGHT), (RIGHT, None))

    def test_reverse_is_immediate_and_clears_the_queue(self):
        self.assertEqual(self.press(LEFT, queued=UP), (LEFT, None))

    def test_open_turn_is_queued(self):
        self.assertEqual(self.press(UP), (RIGHT, UP))

    def test_blocked_turn_clears_the_queue(self):
        # The case from the spec: UP was queued (valid), then DOWN (a wall).
        self.assertEqual(self.press(DOWN, queued=UP), (RIGHT, None))

    def test_blocked_turn_with_nothing_queued(self):
        self.assertEqual(self.press(DOWN), (RIGHT, None))


class ReplacingTheQueue(unittest.TestCase):
    def test_a_newer_valid_turn_replaces_the_older_one(self):
        x, y = CROSSROADS                  # up AND down are both open here
        d, q = press(x, y, RIGHT, None, UP, boards, WALKABLE)
        self.assertEqual((d, q), (RIGHT, UP))
        d, q = press(x, y, RIGHT, q, DOWN, boards, WALKABLE)
        self.assertEqual((d, q), (RIGHT, DOWN))

    def test_the_player_can_change_their_mind_back_to_straight(self):
        x, y = CROSSROADS
        d, q = press(x, y, RIGHT, None, UP, boards, WALKABLE)
        d, q = press(x, y, RIGHT, q, RIGHT, boards, WALKABLE)
        self.assertEqual((d, q), (RIGHT, None))


class ChecksTheRightTile(unittest.TestCase):
    """A turn is checked against where it would HAPPEN, not where he is."""

    def test_turn_blocked_at_the_tile_he_is_centred_on(self):
        # Exactly centred in (14,23), whose upward neighbour is a wall:
        # pressing UP now is impossible and must not be queued.
        x, y = CENTRE_14
        self.assertEqual(press(x, y, RIGHT, None, UP, boards, WALKABLE), (RIGHT, None))

    def test_same_key_two_pixels_later_is_queued(self):
        # Two pixels on he has passed that centre, so the next one is column 15
        # whose upward neighbour is open: now the same press is accepted.
        x, y = JUST_PAST_14
        self.assertEqual(press(x, y, RIGHT, None, UP, boards, WALKABLE), (RIGHT, UP))

    def test_before_the_centre_the_current_tile_is_what_counts(self):
        # Still 4 px short of column 14's centre, heading right: the next
        # centre is column 14 itself (wall above), so UP is not queued.
        x, y = CENTRE_14[0] - 4, CENTRE_14[1]
        self.assertEqual(press(x, y, RIGHT, None, UP, boards, WALKABLE), (RIGHT, None))


class OtherDirections(unittest.TestCase):
    def test_moving_up_then_pressing_a_sideways_turn(self):
        # Heading UP in column 6 (a pellet corridor): row 5 has open tiles to
        # both left and right of (6,5).
        x, y = CROSSROADS[0], CROSSROADS[1] + 2    # a hair below the centre of (6,5)
        # moving UP, the next centre is still (6,5): not yet reached
        self.assertEqual(press(x, y, UP, None, RIGHT, boards, WALKABLE), (UP, RIGHT))
        self.assertEqual(press(x, y, UP, None, LEFT, boards, WALKABLE), (UP, LEFT))

    def test_reverse_while_heading_up(self):
        x, y = CROSSROADS[0], CROSSROADS[1] + 2
        self.assertEqual(press(x, y, UP, RIGHT, DOWN, boards, WALKABLE), (DOWN, None))


if __name__ == "__main__":
    unittest.main(verbosity=2)
