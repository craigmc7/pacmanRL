"""Corridor drills (drills.py), their GameConfig options and the varied one-ghost stage."""
import contextlib
import io
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
from gymnasium.utils.env_checker import check_env  # noqa: E402

import drills  # noqa: E402
import run_baselines  # noqa: E402
import run_drills  # noqa: E402
import tiles  # noqa: E402
from action_mask import legal_actions  # noqa: E402
from board import boards  # noqa: E402
from config import GameConfig  # noqa: E402
from curriculum import STAGES, make_env  # noqa: E402
from game import Game, reachable_tiles  # noqa: E402
from ghosts import VALID_PATH, bfs  # noqa: E402
from tiles import TILE_W, TILE_H  # noqa: E402

NEW_STAGES = ("corridor_drill", "corridor_drill_test", "one_ghost_no_power_varied")
TOTAL_PELLETS = sum(t in (7, 8) for row in boards for t in row)


def drill_game(seed=0, drill="train", corridor=None):
    return Game(boards, seed, GameConfig(num_ghosts=1, lives=1, power_pellets=False,
                                         drill=drill, drill_corridor=corridor))


def all_starts():
    """Every possible (corridor, Pac-Man tile, gap)."""
    return {(n, p[0], g) for n in drills.CORRIDORS
            for p in (drills.corridor_tiles(n), drills.corridor_tiles(n)[::-1])
            for g in drills.head_on_gaps(boards, p)}


class CorridorTableTest(unittest.TestCase):
    def test_tiles_are_straight_open_and_reachable(self):
        reachable = set(reachable_tiles(boards, (14, 23)))
        self.assertEqual(sorted(drills.CORRIDORS), list(range(1, 24)))
        for n, (a, b) in drills.CORRIDORS.items():
            with self.subTest(corridor=n):
                self.assertTrue(a[0] == b[0] or a[1] == b[1])
                path = drills.corridor_tiles(n)
                self.assertEqual((path[0], path[-1]), (a, b))
                self.assertEqual(len(path), abs(b[0] - a[0]) + abs(b[1] - a[1]) + 1)
                for t in path:
                    self.assertIn(t, reachable)
                    self.assertTrue(tiles.is_open(boards, VALID_PATH, t))

    def test_split(self):
        train, test = drills.SPLITS["train"], drills.SPLITS["test"]
        self.assertEqual(test, (3, 4, 13, 20, 21))
        self.assertEqual((len(train), len(test)), (18, 5))
        self.assertEqual(set(train) | set(test), set(drills.CORRIDORS))
        self.assertFalse(set(train) & set(test))

    def test_every_corridor_has_a_gap_from_both_ends(self):
        for n in drills.CORRIDORS:
            path = drills.corridor_tiles(n)
            for p in (path, path[::-1]):
                gaps = drills.head_on_gaps(boards, p)
                self.assertTrue(gaps, n)
                self.assertTrue(all(4 <= g <= min(8, len(p) - 1) for g in gaps))

    def test_gaps_skip_side_openings(self):
        # Corridor 1 from the left: tile index 5 is column 6, where a path leads down.
        self.assertEqual(drills.head_on_gaps(boards, drills.corridor_tiles(1)), [4, 6, 7, 8])


class SpawnTest(unittest.TestCase):
    def test_train_never_draws_held_out(self):
        rng = random.Random(0)
        train = {drills.pick_spawn(boards, rng, "train").corridor for _ in range(3000)}
        test = {drills.pick_spawn(boards, rng, "test").corridor for _ in range(1000)}
        self.assertEqual(train, set(drills.SPLITS["train"]))
        self.assertEqual(test, set(drills.HELD_OUT))

    def test_both_ends_and_all_gaps_occur(self):
        rng = random.Random(1)
        seen = set()
        for n in drills.CORRIDORS:
            for _ in range(200):
                s = drills.pick_spawn(boards, rng, "train", n)
                seen.add((s.corridor, s.pacman_tile, s.gap))
        self.assertEqual(seen, all_starts())

    def test_spawn_invariants_in_the_game(self):
        for seed in range(600):
            split = "train" if seed % 2 else "test"
            g = drill_game(seed, split)
            s, ghost, p = g.drill_spawn, g.ghosts[0], g.player
            path = drills.corridor_tiles(s.corridor)
            self.assertIn(s.corridor, drills.SPLITS[split])
            self.assertIn(s.pacman_tile, (path[0], path[-1]))
            if s.pacman_tile != path[0]:
                path.reverse()
            self.assertTrue(4 <= s.gap <= min(8, len(path) - 1))
            self.assertEqual(s.ghost_tile, path[s.gap])
            # Pac-Man centred (a decision point), facing along the corridor
            self.assertEqual((p.x, p.y), tiles.aligned_pixel(*s.pacman_tile))
            self.assertEqual(tiles.neighbour(s.pacman_tile, p.direction), path[1])
            self.assertIsNone(p.queued_turn)
            self.assertTrue(legal_actions(g)[p.direction])
            # ghost on the grid, facing him, outside the cage, derived values refreshed
            self.assertEqual((ghost.x, ghost.y),
                             (s.ghost_tile[0] * TILE_W, s.ghost_tile[1] * TILE_H))
            self.assertEqual(ghost.direction, tiles.OPPOSITE[p.direction])
            self.assertEqual((ghost.centerx, ghost.centery), (ghost.x + 12, ghost.y + 11))
            self.assertFalse(ghost.spawn or ghost.dead or ghost.box)
            self.assertTrue(ghost.turns[ghost.direction])
            # thinned pellets, none under him, count consistent
            left = sum(t in (7, 8) for row in g.level for t in row)
            self.assertEqual(g.pellets_left, left)
            self.assertTrue(1 <= left <= TOTAL_PELLETS)
            self.assertNotIn(g.level[s.pacman_tile[1]][s.pacman_tile[0]], (7, 8))
            g.tick()
            self.assertFalse(g.died)

    def test_pellet_fraction_varies(self):
        counts = [drill_game(seed).pellets_left for seed in range(100)]
        self.assertGreaterEqual(min(counts), 0.2 * TOTAL_PELLETS - 2)
        self.assertLess(min(counts), 0.4 * TOTAL_PELLETS)
        self.assertGreater(max(counts), 0.8 * TOTAL_PELLETS)

    def test_same_seed_same_spawn(self):
        for seed in range(20):
            a, b = drill_game(seed), drill_game(seed)
            self.assertEqual((a.drill_spawn, a.level), (b.drill_spawn, b.level))
        self.assertGreater(len({drill_game(s).drill_spawn for s in range(20)}), 10)

    def test_forced_corridor_survives_reset(self):
        g = drill_game(drill="train", corridor=20)      # forcing works for a held-out one too
        for seed in range(20):
            g.reset(seed)
            self.assertEqual(g.drill_spawn.corridor, 20)

    def test_default_game_has_no_drill(self):
        self.assertIsNone(Game(boards, 0).drill_spawn)

    def test_ghost_approaches_on_frame_one_and_stays_on_the_grid(self):
        """Every corridor, end and gap: 2 px towards Pac-Man on frame 1, then the ghost keeps
        moving and is always aligned on at least one axis (a 1 px drift would break that)."""
        seen = set()
        for n in drills.CORRIDORS:
            for seed in range(60):
                g = drill_game(seed, corridor=n)
                s, ghost = g.drill_spawn, g.ghosts[0]
                seen.add((n, s.pacman_tile, s.gap))
                dc, dr = tiles.DELTA[tiles.OPPOSITE[s.direction]]
                x0, y0 = ghost.x, ghost.y
                for frame in range(300):
                    before = (ghost.x, ghost.y)
                    g.tick()
                    if g.game_over:
                        break           # the ghost has just been sent back to its spawn
                    if frame == 0:
                        self.assertEqual((ghost.x, ghost.y), (x0 + 2 * dc, y0 + 2 * dr))
                    moved = abs(ghost.x - before[0]) + abs(ghost.y - before[1])
                    self.assertEqual(moved, 2, (n, seed, frame))
                    self.assertTrue(ghost.x % TILE_W == 0 or ghost.y % TILE_H == 0,
                                    (n, seed, frame))
                    self.assertEqual((ghost.x % 2, ghost.y % 2), (0, 0))
        self.assertEqual(seen, all_starts())


class ConfigTest(unittest.TestCase):
    def test_invalid(self):
        ok = {"num_ghosts": 1, "drill": "train"}
        for change in ({"drill": "all"}, {"drill": True}, {"num_ghosts": 0}, {"num_ghosts": 2},
                       {"pellets": "single"}, {"random_start": True}, {"pellet_keep_min": 0.5},
                       {"drill_corridor": 0}, {"drill_corridor": 24}, {"drill_corridor": 1.0},
                       {"drill_corridor": True}, {"drill": None, "drill_corridor": 1}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                GameConfig(**{**ok, **change})
        GameConfig(**ok, drill_corridor=23)

    def test_stages(self):
        for name, split in (("corridor_drill", "train"), ("corridor_drill_test", "test")):
            config, max_frames = STAGES[name]
            self.assertEqual(config, GameConfig(num_ghosts=1, lives=1, power_pellets=False,
                                                drill=split))
            self.assertEqual(max_frames, 300)
        self.assertEqual(STAGES["one_ghost_no_power_varied"][0], GameConfig(
            num_ghosts=1, lives=3, power_pellets=False, random_start=True, pellet_keep_min=0.2))

    def test_run_baselines_skips_new_stages(self):
        self.assertEqual(run_baselines.TABLE_STAGES, [
            "reach_target", "clear_pellets", "one_ghost_no_power", "one_ghost", "full_game"])


class VariedGhostStartTest(unittest.TestCase):
    def test_never_starts_near_a_ghost(self):
        for num_ghosts in (1, 4):
            g = Game(boards, 0, GameConfig(num_ghosts=num_ghosts, random_start=True))
            starts = set()
            for seed in range(500):
                g.reset(seed)
                start = tiles.true_tile(g.player.x, g.player.y)
                starts.add(start)
                for ghost in g.ghosts:
                    # ghosts.bfs walks through the gate: an independent distance check
                    spawn_tile = (ghost.centerx // TILE_W, ghost.centery // TILE_H)
                    self.assertGreater(len(bfs(g.level, spawn_tile, start)) - 1, 8)
            self.assertGreater(len(starts), 100)

    def test_stage_has_thinned_pellets_and_one_ghost(self):
        env = make_env("one_ghost_no_power_varied")
        counts = {env.reset(seed=s)[1]["pellets_left"] for s in range(20)}
        self.assertGreater(len(counts), 10)
        self.assertEqual(len(env.game.ghosts), 1)


class EnvTest(unittest.TestCase):
    def test_check_env_and_random_play_both_obs_modes(self):
        for name in NEW_STAGES:
            for mode in ("vector", "grid"):
                with self.subTest(stage=name, obs=mode):
                    check_env(make_env(name, obs_mode=mode, max_frames=300),
                              skip_render_check=True)
                    env = make_env(name, obs_mode=mode)
                    for seed in range(5):
                        rng = np.random.default_rng(seed)
                        env.reset(seed=seed)
                        done = False
                        while not done:
                            mask = env.action_masks()
                            self.assertTrue(mask.any())
                            obs, _, term, trunc, _ = env.step(
                                int(rng.choice(np.flatnonzero(mask))))
                            self.assertTrue(env.observation_space.contains(obs))
                            done = term or trunc


class RunDrillsTest(unittest.TestCase):
    def test_straight_on_keeps_start_direction_else_does_not_reverse(self):
        act = run_drills.straight_on()
        rng = np.random.default_rng(0)
        env = make_env("corridor_drill")
        obs, _ = env.reset(seed=0)
        start = env.game.player.direction
        self.assertEqual(act(obs, np.ones(4, bool), rng), start)
        mask = np.ones(4, bool)
        mask[start] = False                  # closed: any other legal move except reversing
        for _ in range(30):
            self.assertNotIn(act(obs, mask, rng), (start, start ^ 1))

    def test_death_rates(self):
        a = run_drills.corridor_death_rates(13, 10)
        self.assertEqual(a, run_drills.corridor_death_rates(13, 10))
        self.assertEqual(set(a), {"straight_on", "greedy_pellet", "greedy_flee"})
        # corridor 13 has no junction between its ends: walking straight on must meet the ghost
        self.assertEqual(a["straight_on"], 1.0)

    def test_table_lists_every_corridor(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            run_drills.main(["--episodes", "1"])
        lines = out.getvalue().splitlines()
        self.assertEqual(len(lines), 2 + 23 + 2)
        self.assertEqual(sum("held-out" in line for line in lines), 5 + 1)


if __name__ == "__main__":
    unittest.main()
