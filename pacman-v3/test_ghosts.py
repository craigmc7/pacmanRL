"""Tests for ghosts.py (pure ghost logic, no pygame). Run from the repo root:

    python pacman-v3/test_ghosts.py
"""
import copy
import unittest

from board import boards
from ghosts import Ghost, bfs, make_ghosts, overlaps
from tiles import TILE_W, TILE_H


def make(x, y, id=0, direction=0, dead=False, box=False, speed=2):
    # A private copy of the maze, so no test can disturb another.
    return Ghost(x, y, speed, dead, id, direction, box, copy.deepcopy(boards))


class Bfs(unittest.TestCase):
    def test_path_starts_and_ends_where_asked_and_steps_one_tile(self):
        path = bfs(boards, (1, 1), (6, 1))
        self.assertEqual(path[0], (1, 1))
        self.assertEqual(path[-1], (6, 1))
        for (x1, y1), (x2, y2) in zip(path, path[1:]):
            self.assertEqual(abs(x1 - x2) + abs(y1 - y2), 1)

    def test_start_equals_end_is_a_one_tile_path(self):
        self.assertEqual(bfs(boards, (1, 1), (1, 1)), [(1, 1)])

    def test_unreachable_target_gives_none(self):
        self.assertIsNone(bfs(boards, (1, 1), (0, 0)))   # (0, 0) is a wall corner


class Spawn(unittest.TestCase):
    def test_inside_the_cage_area(self):
        self.assertTrue(make(338, 312).spawn)
        self.assertTrue(make(364, 336, id=3).spawn)

    def test_outside_the_cage_area(self):
        self.assertFalse(make(338, 264).spawn)     # Blinky's start, above the cage


class Collisions(unittest.TestCase):
    def test_blinky_start_can_go_sideways_not_up_or_down(self):
        # Blinky starts on the open row above the cage: right and left open, walls above/below.
        self.assertEqual(make(338, 264).turns, [True, True, False, False])

    def test_dead_ghost_may_pass_down_through_the_gate_but_a_live_one_may_not(self):
        # Blinky's start (338, 264) is directly above the gate (tile 9 at row 12, col 13).
        live = make(338, 264)
        dead = make(338, 264, dead=True)
        self.assertEqual(live.turns[3], False)
        self.assertEqual(dead.turns[3], True)

    def test_leaving_the_screen_wraps_x(self):
        self.assertEqual(make(-1, 264).x, 683)
        self.assertEqual(make(684, 264).x, 0)


class Revive(unittest.TestCase):
    def test_dead_ghost_on_the_home_tile_revives_in_the_cage(self):
        g = make(338, 312, dead=True, direction=1, speed=3)
        self.assertEqual(g.dead_move(), 2)
        self.assertFalse(g.dead)
        self.assertTrue(g.box)
        self.assertEqual((g.x, g.y, g.direction, g.speed), (338, 312, 2, 2))

    def test_dead_ghost_far_away_heads_home_and_stays_dead(self):
        g = make(338, 264, dead=True, direction=0, speed=3)
        g.dead_move()
        self.assertTrue(g.dead)


class Update(unittest.TestCase):
    def test_ghost_in_the_cage_goes_up_at_its_speed(self):
        g = make(338, 312, id=1, direction=2)
        direction = g.update(364, 552, 0)
        self.assertEqual(direction, 2)
        self.assertEqual((g.x, g.y), (338, 310))

    def test_dead_ghost_moves_at_speed_3(self):
        g = make(338, 264, dead=True)
        g.update(364, 552, 0)
        self.assertEqual(g.speed, 3)

    def test_ghost_just_out_of_the_cage_is_forced_to_normal_speed(self):
        g = make(338, 264, box=True, speed=1)
        g.update(364, 552, 0)
        self.assertEqual(g.speed, 2)


class ResetAndHelpers(unittest.TestCase):
    SPAWNS = [(338, 264, 0), (338, 312, 2), (364, 312, 2), (364, 336, 2)]

    def test_make_ghosts_places_all_four_at_their_spawns(self):
        ghosts = make_ghosts(copy.deepcopy(boards))
        self.assertEqual([g.id for g in ghosts], [0, 1, 2, 3])
        self.assertEqual([(g.x, g.y, g.direction) for g in ghosts], self.SPAWNS)
        for g in ghosts:
            self.assertEqual((g.dead, g.box, g.speed), (False, False, 2))

    def test_reset_restores_each_ghosts_spawn_and_clears_flags(self):
        for id, spawn in enumerate(self.SPAWNS):
            g = make(100, 100, id=id, direction=1, dead=True, box=True, speed=3)
            g.reset()
            self.assertEqual((g.x, g.y, g.direction), spawn)
            self.assertEqual((g.dead, g.box, g.speed), (False, False, 2))

    def test_refresh_recomputes_centre_cage_flag_and_turns(self):
        g = make(338, 264)
        g.x, g.y = 338, 312               # moved into the cage area
        self.assertEqual((g.centerx, g.centery), (350, 275))   # still the old centre
        g.refresh()
        self.assertEqual((g.centerx, g.centery), (350, 323))
        self.assertTrue(g.spawn)

    def test_overlaps_is_a_15_px_box_around_pacmans_centre_inclusive(self):
        g = make(338, 264)                # centre (350, 275)
        self.assertTrue(overlaps(g, 350, 275))
        self.assertTrue(overlaps(g, 365, 290))
        self.assertTrue(overlaps(g, 335, 260))
        self.assertFalse(overlaps(g, 366, 275))
        self.assertFalse(overlaps(g, 350, 291))


if __name__ == "__main__":
    unittest.main()
