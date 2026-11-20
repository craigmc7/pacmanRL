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

    def test_bad_variation_values(self):
        for kw in ({"random_start": 1}, {"random_start": "yes"}, {"pellet_keep_min": 0},
                   {"pellet_keep_min": -0.5}, {"pellet_keep_min": 1.5}, {"pellet_keep_min": "0.5"},
                   {"pellet_keep_min": True},
                   # both options need a ghostless, all-pellets game
                   {"random_start": True}, {"pellet_keep_min": 0.5},
                   {"random_start": True, "num_ghosts": 1},
                   {"random_start": True, "num_ghosts": 0, "pellets": "single"},
                   {"pellet_keep_min": 0.5, "num_ghosts": 0, "pellets": "single"}):
            with self.assertRaises(ValueError, msg=str(kw)):
                GameConfig(**kw)
        GameConfig(num_ghosts=0, random_start=True, pellet_keep_min=0.2)    # valid

    def test_defaults(self):
        c = GameConfig()
        self.assertEqual((c.num_ghosts, c.lives, c.power_pellets, c.pellets), (4, 3, True, "all"))
        self.assertEqual((c.random_start, c.pellet_keep_min), (False, 1.0))
        self.assertEqual(Game(copy.deepcopy(boards), seed=0).config, c)


class Varied(unittest.TestCase):
    """random_start / pellet_keep_min: varied starting situations on a ghostless maze."""

    def test_defaults_keep_normal_start_and_all_pellets(self):
        g = make(seed=3, num_ghosts=0)
        self.assertEqual((g.player.x, g.player.y, g.player.direction), (364, 552, 0))
        self.assertEqual(g.pellets_left, len(tiles_with(boards, (7, 8))))

    def test_random_start_walkable_reachable_and_varies(self):
        normal = tiles.true_tile(364, 552)
        starts = set()
        for seed in range(60):
            g = make(seed=seed, num_ghosts=0, random_start=True)
            p = g.player
            self.assertEqual((p.x % TILE_W, p.y % TILE_H), (0, 0))      # centred in a tile
            self.assertEqual(p.direction, 0)
            tile = tiles.true_tile(p.x, p.y)
            self.assertEqual(tile, (p.x // TILE_W, p.y // TILE_H))
            self.assertIn(g.level[tile[1]][tile[0]], (0, 7, 8))          # not wall, gate or void
            self.assertIn(tile, walk_distances(g.level, normal))        # reachable
            starts.add(tile)
        self.assertGreater(len(starts), 20)

    def test_random_start_never_in_the_cage(self):
        cage = {t for t in walk_distances(boards, (14, 14))} - set(walk_distances(boards, (14, 23)))
        for seed in range(100):
            g = make(seed=seed, num_ghosts=0, random_start=True)
            self.assertNotIn(tiles.true_tile(g.player.x, g.player.y), cage)

    def test_seeding(self):
        def snap(seed):
            g = make(seed=seed, num_ghosts=0, random_start=True, pellet_keep_min=0.2)
            return (g.player.x, g.player.y, tuple(map(tuple, g.level)))
        self.assertEqual(snap(5), snap(5))
        self.assertNotEqual(snap(5), snap(6))
        g = make(seed=5, num_ghosts=0, random_start=True, pellet_keep_min=0.2)
        g.reset(5)
        self.assertEqual((g.player.x, g.player.y, tuple(map(tuple, g.level))), snap(5))

    def test_pellet_fraction_bounds_and_start_tile_free(self):
        total = len(tiles_with(boards, (7, 8)))
        fractions = []
        for seed in range(150):
            g = make(seed=seed, num_ghosts=0, power_pellets=False, random_start=True,
                     pellet_keep_min=0.2)
            left = len(tiles_with(g.level, (7, 8)))
            self.assertEqual(g.pellets_left, left)
            self.assertGreaterEqual(left, 1)
            self.assertLessEqual(left, total)
            self.assertGreaterEqual(left, round(0.2 * (total - 1)))
            fractions.append(left / total)
            c, r = tiles.true_tile(g.player.x, g.player.y)
            self.assertEqual(g.level[r][c], 0)
            self.assertIsNone(g.target)
        self.assertLess(min(fractions), 0.35)       # the whole range is used...
        self.assertGreater(max(fractions), 0.85)    # ...up to nearly everything

    def test_at_least_one_pellet_with_tiny_fraction(self):
        for seed in range(20):
            g = make(seed=seed, num_ghosts=0, pellet_keep_min=1e-9)
            self.assertGreaterEqual(g.pellets_left, 1)

    def test_keep_min_alone_leaves_start_and_removes_only_pellets(self):
        g = make(seed=2, num_ghosts=0, pellet_keep_min=0.5)
        self.assertEqual((g.player.x, g.player.y), (364, 552))
        for r, row in enumerate(g.level):       # only pellets vanish; walls etc. are unchanged
            for c, t in enumerate(row):
                if boards[r][c] not in (7, 8):
                    self.assertEqual(t, boards[r][c])

    def test_play_to_the_end_without_error(self):
        g = make(seed=1, num_ghosts=0, power_pellets=False, random_start=True, pellet_keep_min=0.2)
        rng = random.Random(0)
        for _ in range(3000):
            g.tick([rng.randrange(4)] if rng.random() < 0.1 else [])
            if g.won or g.game_over:
                break
        self.assertFalse(g.game_over)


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
