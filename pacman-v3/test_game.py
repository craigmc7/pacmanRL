"""Unit tests for game.py: drives Game.tick directly, with no pygame and no window."""
import copy
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from board import boards  # noqa: E402
from game import Game  # noqa: E402
from ghosts import SPAWNS  # noqa: E402
import player as player_module  # noqa: E402


def new_game():
    # The game eats pellets out of the maze it is given, so every test gets its own copy.
    return Game(copy.deepcopy(boards), seed=0)


def ghost_positions(g):
    return [(gh.x, gh.y, gh.direction) for gh in g.ghosts]


class Seeding(unittest.TestCase):
    """Each Game owns its random stream (Game.rng), so a seed fixes the whole run."""

    def run_ticks(self, g, n):
        out = []
        for _ in range(n):
            g.tick([])
            out.append(ghost_positions(g))
        return out

    def new(self, seed):
        return Game(copy.deepcopy(boards), seed=seed)

    def test_same_seed_same_ghost_positions(self):
        self.assertEqual(self.run_ticks(self.new(5), 600), self.run_ticks(self.new(5), 600))

    def test_different_seeds_differ(self):
        self.assertNotEqual(self.run_ticks(self.new(1), 600), self.run_ticks(self.new(2), 600))

    def test_interleaved_games_with_same_seed_stay_identical(self):
        a, b = self.new(3), self.new(3)
        for _ in range(600):
            a.tick([])
            b.tick([])
            self.assertEqual(ghost_positions(a), ghost_positions(b))

    def test_global_random_does_not_affect_the_run(self):
        expected = self.run_ticks(self.new(4), 600)
        g = self.new(4)
        out = []
        for _ in range(600):
            random.random()
            random.seed(99)
            g.tick([])
            out.append(ghost_positions(g))
        self.assertEqual(out, expected)


class GameTick(unittest.TestCase):
    def test_starts_in_the_expected_state(self):
        g = new_game()
        self.assertEqual((g.score, g.lives, g.power, g.ghostspeed), (0, 3, False, 2))
        self.assertEqual((g.player.x, g.player.y), (364, 552))
        self.assertEqual([(gh.x, gh.y) for gh in g.ghosts], [(x, y) for x, y, _ in SPAWNS])

    def test_player_moves_two_pixels_a_frame(self):
        g = new_game()
        g.tick()
        self.assertEqual((g.player.x, g.player.y), (366, 552))

    def test_ghosts_leave_the_cage(self):
        g = new_game()
        for _ in range(300):
            g.tick()
        # Inky (id 2) starts inside the cage area and must have walked out of it.
        self.assertFalse(g.ghosts[2].check_spawn())

    def test_pellet_is_worth_ten(self):
        g = new_game()
        for _ in range(40):
            g.tick()
            if g.score:
                break
        self.assertEqual(g.score, 10)
        self.assertEqual(g.pelletsEaten, 1)
        self.assertFalse(g.power)

    def test_power_pellet_starts_power(self):
        g = new_game()
        g.level[23][15] = 8             # a power pellet right ahead of Pac-Man
        for _ in range(40):
            g.tick()
            if g.score:
                break
        self.assertEqual(g.score, 50)
        self.assertTrue(g.power)
        self.assertEqual(g.ghostspeed, 1)
        self.assertEqual(g.powertimer, 1)   # reset to 0, then the same frame's tick makes it 1

    def test_power_runs_out(self):
        g = new_game()
        g.power, g.ghostspeed, g.powertimer = True, 1, 950
        g.tick()
        self.assertFalse(g.power)
        self.assertEqual((g.ghostspeed, g.powertimer), (2, 0))

    def test_touching_a_ghost_costs_a_life_and_resets(self):
        g = new_game()
        for _ in range(5):
            g.tick()
        g.ghosts[0].x, g.ghosts[0].y = g.player.x, g.player.y
        g.tick()
        self.assertTrue(g.died)
        self.assertEqual(g.lives, 2)
        self.assertFalse(g.game_over)
        self.assertEqual((g.player.x, g.player.y, g.player.direction, g.player.queued_turn),
                         (player_module.START_X, player_module.START_Y, player_module.START_DIRECTION, None))
        self.assertEqual([(gh.x, gh.y) for gh in g.ghosts], [(x, y) for x, y, _ in SPAWNS])

    def test_game_over_is_flagged_one_frame_after_the_last_life(self):
        g = new_game()
        g.lives = 1
        g.ghosts[0].x, g.ghosts[0].y = g.player.x, g.player.y
        g.tick()
        self.assertEqual(g.lives, 0)
        self.assertTrue(g.died)
        self.assertFalse(g.game_over)       # old quirk: the death frame skips the lives==0 check
        g.tick()
        self.assertTrue(g.game_over)

    def test_a_reverse_press_turns_him_round_in_the_same_frame(self):
        g = new_game()
        g.tick([1])                         # LEFT while heading right: reverses at once
        self.assertEqual((g.player.direction, g.player.x), (1, 362))


if __name__ == "__main__":
    unittest.main()
