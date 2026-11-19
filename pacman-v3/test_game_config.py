"""Tests for the curriculum switches (config.py + Game(config=...)). No pygame."""
import collections
import copy
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from board import boards  # noqa: E402
from config import GameConfig  # noqa: E402
import tiles  # noqa: E402
from game import Game  # noqa: E402
from ghosts import VALID_PATH  # noqa: E402
from player import Player  # noqa: E402
from tiles import TILE_W, TILE_H  # noqa: E402


def make(seed=0, **kw):
    return Game(copy.deepcopy(boards), seed=seed, config=GameConfig(**kw))


def tiles_with(level, codes):
    return [(c, r) for r, row in enumerate(level) for c, t in enumerate(row) if t in codes]


def place_next_to(g, c, r):
    """Put Pac-Man, centred, on a walkable neighbour of tile (c, r), facing it."""
    for dc, dr, d in ((-1, 0, 0), (1, 0, 1), (0, 1, 2), (0, -1, 3)):
        nc, nr = c + dc, r + dr
        if boards[nr][nc] in (0, 7, 8):
            g.player.x, g.player.y, g.player.direction = nc * TILE_W, nr * TILE_H, d
            return
    raise AssertionError("no walkable neighbour")


def walk_distances(level, start):
    """Breadth-first search: {tile: moves from start} over walkable tiles (ghosts.VALID_PATH)."""
    dist = {start: 0}
    queue = collections.deque([start])
    while queue:
        cur = queue.popleft()
        for d in range(4):
            nxt = tiles.neighbour(cur, d)
            if nxt not in dist and tiles.is_open(level, VALID_PATH, nxt):
                dist[nxt] = dist[cur] + 1
                queue.append(nxt)
    return dist


class Validation(unittest.TestCase):
    def test_bad_values(self):
        for kw in ({"num_ghosts": -1}, {"num_ghosts": 5}, {"lives": 0},
                   {"pellets": "some"}):
            with self.assertRaises(ValueError, msg=str(kw)):
                GameConfig(**kw)

    def test_defaults(self):
        c = GameConfig()
        self.assertEqual((c.num_ghosts, c.lives, c.power_pellets, c.pellets), (4, 3, True, "all"))
        self.assertEqual(Game(copy.deepcopy(boards), seed=0).config, c)


class Ghosts(unittest.TestCase):
    def test_counts_and_ids(self):
        for n in range(5):
            g = make(num_ghosts=n)
            self.assertEqual([gh.id for gh in g.ghosts], list(range(n)))

    def test_no_ghosts_no_death_over_random_run(self):
        g = make(seed=1, num_ghosts=0)
        r = random.Random(3)
        for _ in range(2000):
            g.tick([r.randrange(4)] if r.random() < 0.05 else [])
            self.assertFalse(g.died)
        self.assertEqual(g.lives, 3)

    def test_fewer_ghosts_run_and_reset(self):
        g = make(seed=2, num_ghosts=2)
        for _ in range(500):
            g.tick([])
        g.life_lost()
        self.assertEqual(len(g.ghosts), 2)


class Lives(unittest.TestCase):
    def test_lives_and_game_over(self):
        g = make(lives=2)
        self.assertEqual(g.lives, 2)
        for expected in (1, 0):
            gh = g.ghosts[0]
            gh.x, gh.y = g.player.x, g.player.y     # force an overlap
            g.tick([])
            self.assertTrue(g.died)
            self.assertEqual(g.lives, expected)
        self.assertTrue(g.game_over)


class PowerPellets(unittest.TestCase):
    def test_no_power_pellets(self):
        g = make(power_pellets=False)
        self.assertEqual(tiles_with(g.level, (8,)), [])
        orig = tiles_with(boards, (8,))
        self.assertTrue(orig)
        self.assertEqual(g.pellets_left, len(tiles_with(boards, (7, 8))))
        c, r = orig[0]
        self.assertEqual(g.level[r][c], 7)
        g.score = 0
        self.assertEqual(g.pellet_score(c * TILE_W + 13, r * TILE_H + 12), 10)

    def test_no_power_triggered(self):
        g = make(power_pellets=False, num_ghosts=0)
        c, r = tiles_with(boards, (8,))[0]
        place_next_to(g, c, r)
        for _ in range(30):
            g.tick([])
        self.assertFalse(g.power)
        self.assertEqual(g.level[r][c], 0)


class Single(unittest.TestCase):
    def test_one_pellet_not_on_start(self):
        for seed in range(20):
            g = make(seed=seed, pellets="single")
            ps = tiles_with(g.level, (7, 8))
            self.assertEqual(len(ps), 1)
            self.assertEqual(g.pellets_left, 1)
            self.assertEqual(ps[0], g.target)
            self.assertNotEqual(ps[0], tiles.true_tile(g.player.x, g.player.y))
            self.assertIn(boards[ps[0][1]][ps[0][0]], (7, 8))

    def test_every_candidate_target_reachable_from_start(self):
        # The target is drawn from ALL pellets except the start tile, so each must be reachable.
        start = tiles.true_tile(Player().x, Player().y)
        reach = walk_distances(boards, start)
        candidates = [t for t in tiles_with(boards, (7, 8)) if t != start]
        self.assertTrue(candidates)
        for t in candidates:
            self.assertIn(t, reach, f"pellet {t} unreachable from {start}")
            self.assertGreater(reach[t], 0)

    def test_seeding(self):
        self.assertEqual(make(seed=4, pellets="single").target, make(seed=4, pellets="single").target)
        a = make(seed=4, pellets="single")
        a.reset(9)
        self.assertEqual(a.target, make(seed=9, pellets="single").target)
        self.assertGreater(len({make(seed=s, pellets="single").target for s in range(30)}), 1)

    def test_ghosts_see_edited_level(self):
        g = make(pellets="single")
        self.assertTrue(all(gh.board is g.level for gh in g.ghosts))

    def test_reaching_target_wins(self):
        g = make(seed=5, pellets="single", num_ghosts=0, power_pellets=False)
        c, r = g.target
        place_next_to(g, c, r)
        for _ in range(30):
            g.tick([])
            if g.won:
                break
        self.assertTrue(g.won)
        self.assertEqual(g.score, 10)
        g.tick([])
        self.assertEqual(g.score, 10)

    def test_board_untouched(self):
        b = copy.deepcopy(boards)
        g = Game(b, seed=0, config=GameConfig(pellets="single", power_pellets=False))
        g.reset(1)
        self.assertEqual(b, boards)


if __name__ == "__main__":
    unittest.main()
