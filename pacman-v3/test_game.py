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
        saved = random.getstate()        # do not leak seed(99) into other tests
        try:
            for _ in range(600):
                random.random()
                random.seed(99)
                g.tick([])
                out.append(ghost_positions(g))
        finally:
            random.setstate(saved)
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

    def kill(self, g):
        g.ghosts[0].x, g.ghosts[0].y = g.player.x, g.player.y
        g.tick()

    def snapshot(self, g):
        return (g.player.x, g.player.y, g.player.direction, g.score, g.lives, g.powertimer,
                g.died, g.game_over, ghost_positions(g))

    def test_game_over_on_the_same_frame_as_the_third_death(self):
        g = new_game()
        for expected_lives in (2, 1):
            self.kill(g)
            self.assertEqual(g.lives, expected_lives)
            self.assertFalse(g.game_over)   # not over while a life remains
        self.kill(g)
        self.assertEqual(g.lives, 0)
        self.assertTrue(g.died)
        self.assertTrue(g.game_over)

    def test_tick_after_game_over_changes_nothing(self):
        g = new_game()
        g.lives = 1
        self.kill(g)
        self.assertTrue(g.game_over)
        g.ghosts[1].x, g.ghosts[1].y = g.player.x, g.player.y   # would be a 4th death
        before = self.snapshot(g)
        for _ in range(5):
            g.tick([1])
        self.assertEqual(self.snapshot(g), before)
        self.assertEqual(g.lives, 0)        # never negative

    def test_a_reverse_press_turns_him_round_in_the_same_frame(self):
        g = new_game()
        g.tick([1])                         # LEFT while heading right: reverses at once
        self.assertEqual((g.player.direction, g.player.x), (1, 362))


class OwnMazeAndReset(unittest.TestCase):
    def play(self, g, n):
        for _ in range(n):
            g.tick()

    def snapshot(self, g):
        return (ghost_positions(g), (g.player.x, g.player.y, g.player.direction), g.score)

    def test_passed_board_is_not_mutated(self):
        original = copy.deepcopy(boards)
        g = Game(boards, seed=0)
        self.play(g, 60)
        self.assertGreater(g.score, 0)
        self.assertEqual(boards, original)
        self.assertIsNot(g.level, boards)

    def test_two_games_from_one_board_are_independent(self):
        a, b = Game(boards, seed=0), Game(boards, seed=0)
        self.play(a, 60)
        self.assertGreater(a.score, 0)
        self.assertEqual(b.level, boards)
        self.assertNotEqual(a.level, b.level)

    def test_reset_matches_a_brand_new_game(self):
        g = Game(boards, seed=1)
        self.play(g, 300)
        g.reset(seed=7)
        fresh = Game(boards, seed=7)
        self.assertEqual(self.snapshot(g), self.snapshot(fresh))
        for _ in range(300):
            g.tick()
            fresh.tick()
            self.assertEqual(self.snapshot(g), self.snapshot(fresh))

    def test_reset_restores_everything(self):
        g = Game(boards, seed=0)
        self.play(g, 60)
        g.lives, g.power, g.powertimer, g.ghostspeed = 1, True, 50, 1
        g.numGhostsEaten, g.died, g.game_over = 2, True, True
        g.reset(seed=0)
        self.assertEqual(g.level, boards)
        self.assertEqual((g.score, g.lives, g.power, g.powertimer, g.ghostspeed), (0, 3, False, 0, 2))
        self.assertEqual((g.numGhostsEaten, g.pelletsEaten, g.died, g.game_over), (0, 0, False, False))
        self.assertEqual((g.player.x, g.player.y), (364, 552))
        self.assertEqual([(gh.x, gh.y) for gh in g.ghosts], [(x, y) for x, y, _ in SPAWNS])
        for gh in g.ghosts:
            self.assertIs(gh.board, g.level)

    def test_same_seed_twice_via_reset_is_identical(self):
        g = Game(boards, seed=0)
        runs = []
        for _ in range(2):
            g.reset(seed=3)
            self.play(g, 400)
            runs.append(self.snapshot(g))
        self.assertEqual(runs[0], runs[1])


class Winning(unittest.TestCase):
    """The game is won in the frame the last pellet (7 or 8) is eaten; then tick is a no-op."""

    def count(self, level):
        return sum(tile in (7, 8) for row in level for tile in row)

    def one_pellet_left(self, keep=(23, 15)):
        """A game where only the pellet at `keep` (row, col) is left; Pac-Man heads right toward it."""
        g = new_game()
        for r, row in enumerate(g.level):
            for c, tile in enumerate(row):
                if tile in (7, 8) and (r, c) != keep:
                    row[c] = 0
        g.pellets_left = self.count(g.level)
        return g

    def test_fresh_game_counts_the_pellets_and_has_not_won(self):
        g = new_game()
        self.assertEqual(g.pellets_left, self.count(boards))
        self.assertGreater(g.pellets_left, 0)
        self.assertFalse(g.won)

    def test_wins_on_the_frame_the_last_pellet_is_eaten_not_before(self):
        g = self.one_pellet_left()
        self.assertEqual(g.pellets_left, 1)
        for _ in range(40):
            g.tick()
            if g.won:
                break
            self.assertEqual(g.pellets_left, 1)
        self.assertTrue(g.won)
        self.assertEqual(g.pellets_left, 0)
        self.assertEqual(self.count(g.level), 0)
        self.assertFalse(g.game_over)

    def test_the_last_pellet_can_be_a_power_pellet(self):
        g = self.one_pellet_left()
        g.level[23][15] = 8
        for _ in range(40):
            g.tick()
            if g.won:
                break
        self.assertTrue(g.won)
        self.assertTrue(g.power)

    def test_won_is_frozen(self):
        g = self.one_pellet_left()
        while not g.won:
            g.tick()
        before = (g.player.x, g.player.y, g.score, g.powertimer, ghost_positions(g))
        for _ in range(5):
            g.tick([2])
        self.assertEqual((g.player.x, g.player.y, g.score, g.powertimer, ghost_positions(g)), before)

    def last_pellet_frame_with_ghost_on_top(self, lives):
        g = self.one_pellet_left()
        g.lives = lives
        for _ in range(40):
            probe = copy.deepcopy(g)
            probe.tick()
            if probe.won:
                break
            g.tick()
        else:
            self.fail("never reached the last pellet")
        g.ghosts[0].x, g.ghosts[0].y = g.player.x, g.player.y
        g.tick()
        return g

    def test_a_non_fatal_death_on_the_last_pellet_frame_still_wins(self):
        g = self.last_pellet_frame_with_ghost_on_top(lives=3)
        self.assertTrue(g.died)
        self.assertEqual(g.lives, 2)
        self.assertTrue(g.won)
        self.assertFalse(g.game_over)
        before = (g.player.x, g.player.y, g.lives, ghost_positions(g))
        g.tick()
        self.assertEqual((g.player.x, g.player.y, g.lives, ghost_positions(g)), before)

    def test_fatal_death_on_the_last_pellet_frame_is_game_over_not_a_win(self):
        g = self.last_pellet_frame_with_ghost_on_top(lives=1)
        self.assertTrue(g.game_over)
        self.assertFalse(g.won)

    def test_reset_clears_won_and_restores_the_pellet_count(self):
        g = self.one_pellet_left()
        while not g.won:
            g.tick()
        g.reset(seed=0)
        self.assertFalse(g.won)
        self.assertEqual(g.pellets_left, self.count(boards))


if __name__ == "__main__":
    unittest.main()
