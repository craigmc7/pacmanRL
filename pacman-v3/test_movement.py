"""Tests for movement.py. Run from the repo root:

    python pacman-v3/test_movement.py
"""
import unittest

from board import boards
from tiles import RIGHT, LEFT, UP, DOWN, aligned_pixel
import random

from tiles import TILE_W, TILE_H, true_tile, is_open
from movement import press, step, recheck_held, CORNER_TOLERANCE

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


class Sim:
    """A tiny stand-in for the game loop: one Pac-Man, real board, frame by frame."""

    def __init__(self, x=364, y=552, direction=RIGHT):
        self.x, self.y, self.d, self.q, self.moved = x, y, direction, None, True

    def key(self, k):
        self.d, self.q = press(self.x, self.y, self.d, self.q, k, boards, WALKABLE)

    def tick(self, frames=1):
        for _ in range(frames):
            self.x, self.y, self.d, self.q, self.moved = step(
                self.x, self.y, self.d, self.q, boards, WALKABLE)
        return self

    @property
    def pos(self):
        return (self.x, self.y)


class StepBasics(unittest.TestCase):
    def test_glides_two_pixels_per_frame(self):
        s = Sim()
        s.tick()
        self.assertEqual(s.pos, (366, 552))
        s.tick()
        self.assertEqual(s.pos, (368, 552))

    def test_stops_dead_centre_against_a_wall(self):
        # Row 23 runs right to column 21 then hits a wall. He must stop
        # exactly centred on column 21 (x = 21*26 = 546), not short or past.
        s = Sim().tick(300)
        self.assertEqual(s.pos, (21 * TILE_W, 552))
        self.assertFalse(s.moved)

    def test_a_blocked_turn_leaves_him_moving(self):
        s = Sim()
        s.key(UP)                       # centred on (14,23): wall above -> rejected
        s.tick(60)
        self.assertEqual(s.d, RIGHT)
        self.assertEqual(s.y, 552)


class PerformingTurns(unittest.TestCase):
    def test_early_tap_turns_at_the_next_junction(self):
        s = Sim().tick(1)               # x=366, next centre is column 15
        s.key(UP)
        self.assertEqual(s.q, UP)
        s.tick(11)                      # x=388: still short of column 15's centre (390)
        self.assertEqual((s.d, s.pos), (RIGHT, (388, 552)))
        s.tick(1)                       # x=390: the centre; the turn happens now
        s.tick(1)
        self.assertEqual(s.d, UP)
        self.assertEqual(s.pos, (390, 550))    # moving up, still in column 15's lane
        self.assertIsNone(s.q)

    def test_after_the_turn_he_keeps_gliding_up_the_corridor(self):
        s = Sim().tick(1)
        s.key(UP)
        s.tick(40)
        self.assertEqual(s.d, UP)
        self.assertEqual(s.x, 15 * TILE_W)     # never drifts off the lane
        self.assertLess(s.y, 552)

    def test_changing_mind_to_straight_before_the_junction_cancels_the_turn(self):
        s = Sim().tick(1)
        s.key(UP)
        s.tick(6)
        s.key(RIGHT)                    # cancel
        s.tick(40)
        self.assertEqual(s.d, RIGHT)
        self.assertEqual(s.y, 552)      # sailed past the gap

    def test_blocked_press_cancels_a_queued_turn(self):
        s = Sim().tick(1)
        s.key(UP)
        s.tick(6)
        s.key(DOWN)                     # wall below column 15: clears the queue
        self.assertIsNone(s.q)
        s.tick(40)
        self.assertEqual((s.d, s.y), (RIGHT, 552))

    def test_reverse_while_a_turn_is_queued_takes_effect_immediately(self):
        s = Sim().tick(1)
        s.key(UP)
        s.tick(6)
        s.key(LEFT)
        self.assertEqual((s.d, s.q), (LEFT, None))
        before = s.x
        s.tick(3)
        self.assertEqual(s.x, before - 3 * 2)

    def test_replacing_a_queued_turn_with_another_open_one(self):
        # Crossroads (6,5) opens both ways. Queue UP then change to DOWN.
        s = Sim(x=156 - 8, y=120, direction=RIGHT)
        s.key(UP)
        s.tick(2)
        s.key(DOWN)
        self.assertEqual(s.q, DOWN)
        s.tick(10)
        self.assertEqual(s.d, DOWN)
        self.assertEqual(s.x, 6 * TILE_W)

    def test_stopped_at_a_wall_a_new_turn_goes_straight_away(self):
        s = Sim().tick(300)             # stopped at the end of the corridor, col 21
        self.assertFalse(s.moved)
        s.key(UP)                       # (21,22) is a pellet: open
        s.tick(1)
        self.assertEqual(s.d, UP)
        self.assertTrue(s.moved)



class LatePressForgiveness(unittest.TestCase):
    """A turn pressed just AFTER a junction's centre is still taken (cornering)."""

    def late_up(self, pixels_past):
        # Column 15's centre is x=390. Be `pixels_past` beyond it, heading right.
        s = Sim(x=390 + pixels_past, y=552, direction=RIGHT)
        s.key(UP)
        return s

    def test_accepted_within_the_window(self):
        for over in (2, 4, 6):
            with self.subTest(pixels_past=over):
                s = self.late_up(over)
                self.assertEqual((s.d, s.q), (UP, None))            # turns on the spot

    def test_eases_back_onto_the_corridor_centre_line(self):
        s = self.late_up(6)
        xs = []
        for _ in range(5):
            s.tick()
            xs.append(s.x)
        self.assertEqual(xs, [394, 392, 390, 390, 390])              # 2 px per frame, then straight
        self.assertEqual(s.y, 552 - 5 * 2)                            # moving up the whole time

    def test_rejected_beyond_the_window(self):
        s = self.late_up(8)
        self.assertEqual((s.d, s.q), (RIGHT, None))                  # next junction has no gap above

    def test_not_taken_if_the_passed_tile_has_no_opening(self):
        s = Sim(x=390 + 2, y=552, direction=RIGHT)
        s.key(DOWN)                                                    # wall below column 15
        self.assertEqual((s.d, s.q), (RIGHT, None))

    def test_works_when_travelling_vertically_too(self):
        # Heading DOWN column 6, 4 px past the centre of the crossroads (6,5).
        s = Sim(x=6 * TILE_W, y=5 * TILE_H + 4, direction=DOWN)
        s.key(RIGHT)
        self.assertEqual(s.d, RIGHT)
        s.tick(2)
        self.assertEqual(s.y, 5 * TILE_H)                              # eased onto row 5's centre line

    def test_can_be_switched_off(self):
        import movement
        old = movement.CORNER_TOLERANCE
        movement.CORNER_TOLERANCE = 0
        try:
            s = self.late_up(2)
            self.assertEqual((s.d, s.q), (RIGHT, None))
        finally:
            movement.CORNER_TOLERANCE = old

    def test_held_key_catches_the_junction_just_passed(self):
        # Hold UP; the first gap is column 15. Even if the key only goes down
        # 4 px after its centre it still turns.
        s = Sim(x=390 + 4, y=552, direction=RIGHT)
        s.key(UP)
        self.assertEqual(s.d, UP)


class HeldKeys(unittest.TestCase):
    """Holding an arrow should turn at the first junction that opens up."""

    def run_held(self, key, frames, release_at=None):
        s = Sim()
        held, held_tile = key, None
        # key goes down on frame 0
        s.key(key)
        from tiles import next_decision_tile
        held_tile = next_decision_tile(s.x, s.y, s.d)
        for f in range(frames):
            if release_at is not None and f == release_at:
                held = None
            s.d, s.q, held_tile = recheck_held(
                s.x, s.y, s.d, s.q, held, held_tile, boards, WALKABLE)
            s.tick()
        return s

    def test_holding_up_from_far_away_turns_at_the_first_gap(self):
        # Pressed while centred on column 14 (wall above), so the press itself
        # is rejected. Holding still gets him up column 15.
        s = self.run_held(UP, 40)
        self.assertEqual(s.d, UP)
        self.assertEqual(s.x, 15 * TILE_W)

    def test_holding_down_waits_for_the_first_open_gap_further_on(self):
        # Walls below until column 18; he must carry on past 15..17 and turn there.
        s = self.run_held(DOWN, 80)
        self.assertEqual(s.d, DOWN)
        self.assertEqual(s.x, 18 * TILE_W)

    def test_releasing_the_key_stops_it_turning(self):
        s = self.run_held(UP, 40, release_at=0)
        self.assertEqual(s.d, RIGHT)
        self.assertEqual(s.y, 552)

    def test_holding_the_current_direction_changes_nothing(self):
        s = self.run_held(RIGHT, 40)
        self.assertEqual((s.d, s.y), (RIGHT, 552))


class StressTest(unittest.TestCase):
    """Hammer it with random key presses and check the invariants that keep the
    game sane: he never stands in a wall, never drifts off a corridor lane, and
    a queued turn is always a real direction."""

    def test_random_play_never_breaks_the_rules(self):
        rng = random.Random(1234)
        s = Sim()
        for frame in range(60000):
            if rng.random() < 0.15:
                s.key(rng.randrange(4))
            s.tick()
            self.assertTrue(is_open(boards, WALKABLE, true_tile(s.x, s.y)),
                            f"frame {frame}: inside a wall at {s.pos}")
            # On a corridor's centre line, or at most CORNER_TOLERANCE px off it
            # (the brief sideways easing after a forgiven late turn).
            col, row = true_tile(s.x, s.y)
            ax, ay = aligned_pixel(col, row)
            self.assertTrue(abs(s.x - ax) <= CORNER_TOLERANCE or abs(s.y - ay) <= CORNER_TOLERANCE,
                            f"frame {frame}: off the lane at {s.pos}")
            self.assertEqual(s.x % 2, 0)
            self.assertEqual(s.y % 2, 0)
            self.assertIn(s.q, (None, RIGHT, LEFT, UP, DOWN))

    def test_random_play_with_held_keys_never_breaks_the_rules(self):
        # Same invariants, but keys now go down AND up at random and held keys
        # are re-checked every frame, together with the late-turn forgiveness.
        from tiles import next_decision_tile
        rng = random.Random(99)
        s = Sim()
        held, held_tile = None, None
        for frame in range(60000):
            r = rng.random()
            if r < 0.08:
                held = rng.randrange(4)
                s.key(held)
                held_tile = next_decision_tile(s.x, s.y, s.d)
            elif r < 0.14:
                held = None
            s.d, s.q, held_tile = recheck_held(
                s.x, s.y, s.d, s.q, held, held_tile, boards, WALKABLE)
            s.tick()
            col, row = true_tile(s.x, s.y)
            ax, ay = aligned_pixel(col, row)
            self.assertTrue(is_open(boards, WALKABLE, (col, row)), f"frame {frame}: in a wall at {s.pos}")
            self.assertTrue(abs(s.x - ax) <= CORNER_TOLERANCE or abs(s.y - ay) <= CORNER_TOLERANCE,
                            f"frame {frame}: off the lane at {s.pos}")
            self.assertEqual((s.x % 2, s.y % 2), (0, 0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
