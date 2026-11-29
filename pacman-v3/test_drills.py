"""Corridor drills (drills.py), their GameConfig options and the varied one-ghost stage."""
import contextlib
import io
import os
import random
import sys
import unittest
from unittest import mock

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


def all_spawns():
    """Every possible drill start: each corridor, from both ends, at every gap."""
    out = []
    for n in drills.CORRIDORS:
        for path in (drills.corridor_tiles(n), drills.corridor_tiles(n)[::-1]):
            step = (path[1][0] - path[0][0], path[1][1] - path[0][1])
            direction = next(d for d, s in tiles.DELTA.items() if s == step)
            out += [drills.Spawn(n, path[0], path[g], direction, g)
                    for g in range(4, min(8, len(path) - 1) + 1)]
    return out


def all_starts():
    return {(s.corridor, s.pacman_tile, s.gap) for s in all_spawns()}


def game_at(spawn, seed=0, lives=1):
    """A drill game started at exactly this spawn (instead of a random one)."""
    with mock.patch.object(drills, "pick_spawn", return_value=spawn):
        return Game(boards, seed, GameConfig(num_ghosts=1, lives=lives, power_pellets=False,
                                             drill="train"))


def step_ghost(ghost, center):
    """One frame of one ghost, as Game.tick does it, with Pac-Man (facing right) at `center`."""
    ghost.speed = 2
    ghost.refresh()
    ghost.direction = ghost.update(*center, 0)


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

    def test_every_corridor_is_long_enough_for_the_smallest_gap(self):
        for n in drills.CORRIDORS:
            self.assertGreater(len(drills.corridor_tiles(n)), drills.MIN_GAP, n)


class SpawnTest(unittest.TestCase):
    def test_train_never_draws_held_out(self):
        rng = random.Random(0)
        train = {drills.pick_spawn(rng, "train").corridor for _ in range(3000)}
        test = {drills.pick_spawn(rng, "test").corridor for _ in range(1000)}
        self.assertEqual(train, set(drills.SPLITS["train"]))
        self.assertEqual(test, set(drills.HELD_OUT))

    def test_both_ends_and_all_gaps_occur(self):
        rng = random.Random(1)
        seen = set()
        for n in drills.CORRIDORS:
            for _ in range(200):
                s = drills.pick_spawn(rng, "train", n)
                seen.add((s.corridor, s.pacman_tile, s.gap))
        self.assertEqual(seen, all_starts())

    def test_gap_is_uniform_including_side_opening_tiles(self):
        rng = random.Random(2)
        # Corridor 1 has 12 tiles: gaps 4..8. Gap 5 from the left is a tile with a path down.
        gaps = [drills.pick_spawn(rng, "train", 1).gap for _ in range(5000)]
        for g in range(4, 9):
            self.assertAlmostEqual(gaps.count(g) / 5000, 0.2, delta=0.03)

    def test_every_spawn_is_valid(self):
        for s in all_spawns():
            with self.subTest(spawn=s):
                g = game_at(s)
                ghost = g.ghosts[0]
                self.assertEqual((ghost.x, ghost.y), tiles.aligned_pixel(*s.ghost_tile))
                self.assertEqual(ghost.hold_tile, s.pacman_tile)
                self.assertFalse(ghost.spawn or ghost.dead or ghost.box)
                self.assertTrue(ghost.turns[ghost.direction])
                g.tick()
                self.assertFalse(g.died)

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


class HoldTest(unittest.TestCase):
    """The drill ghost keeps its line until it reaches Pac-Man's starting tile."""

    def test_carrying_straight_on_always_meets_the_ghost(self):
        for s in all_spawns():
            with self.subTest(spawn=s):
                g = game_at(s)
                path = drills.corridor_tiles(s.corridor)
                for _ in range(100):            # at most 8 tiles apart, closing at 4 px/frame
                    g.tick()                    # no key presses: he keeps his start direction
                    if g.game_over:
                        break
                    self.assertIn(tiles.true_tile(g.player.x, g.player.y), path)
                self.assertTrue(g.game_over)

    def test_ghost_keeps_its_line_then_turns_normally(self):
        """Pac-Man is far away from the ghost's point of view, as if he had stepped aside."""
        spawns = all_spawns()
        turned = side_openings_passed = 0
        for s in spawns:
            with self.subTest(spawn=s):
                g = game_at(s, seed=s.gap)
                ghost = g.ghosts[0]
                heading = ghost.direction
                dc, dr = tiles.DELTA[heading]
                far = (1, 29) if s.pacman_tile[1] < 15 else (1, 1)
                center = (far[0] * TILE_W + 13, far[1] * TILE_H + 12)
                sides = (tiles.UP, tiles.DOWN) if dr == 0 else (tiles.RIGHT, tiles.LEFT)
                # openings on the tiles it holds through, from its own to one short of the end
                side_openings_passed += sum(
                    tiles.can_turn(boards, VALID_PATH, (s.pacman_tile[0] - dc * k,
                                                        s.pacman_tile[1] - dr * k), d)
                    for k in range(1, s.gap + 1) for d in sides)
                x0, y0 = ghost.x, ghost.y
                frames = s.gap * (TILE_W if dr == 0 else TILE_H) // 2
                state = g.rng.getstate()
                for f in range(1, frames + 1):
                    step_ghost(ghost, center)
                    self.assertEqual((ghost.x, ghost.y), (x0 + 2 * f * dc, y0 + 2 * f * dr))
                    self.assertEqual(ghost.direction, heading)
                    self.assertEqual(ghost.hold_tile, s.pacman_tile)
                self.assertEqual((ghost.x, ghost.y), tiles.aligned_pixel(*s.pacman_tile))
                self.assertEqual(g.rng.getstate(), state)       # holding draws nothing
                left_line = False
                # 200 frames: not long enough to reach the far corner and stop on him
                for f in range(200):
                    before = (ghost.x, ghost.y)
                    step_ghost(ghost, center)
                    self.assertIsNone(ghost.hold_tile)
                    self.assertEqual(abs(ghost.x - before[0]) + abs(ghost.y - before[1]), 2, f)
                    self.assertTrue(ghost.x % TILE_W == 0 or ghost.y % TILE_H == 0, f)
                    self.assertEqual((ghost.x % 2, ghost.y % 2), (0, 0))
                    left_line |= ghost.direction != heading
                turned += left_line
        self.assertGreater(side_openings_passed, 0)
        # wandering is random: a few may happen to carry straight on for the whole window
        self.assertGreater(turned, 0.9 * len(spawns))

    def test_may_turn_on_the_release_tile_itself(self):
        # Corridor 8, walking up: it ends on a junction, where the released ghost has a choice.
        s = next(s for s in all_spawns() if s.corridor == 8 and s.pacman_tile == (6, 14))
        chosen = set()
        for seed in range(40):
            ghost = game_at(s, seed).ghosts[0]
            while (ghost.x, ghost.y) != tiles.aligned_pixel(*s.pacman_tile):
                step_ghost(ghost, (13, 12))
            step_ghost(ghost, (13, 12))
            chosen.add(ghost.direction)
        self.assertGreater(len(chosen), 1)

    def test_off_by_default(self):
        for seed in range(5):
            self.assertEqual([g.hold_tile for g in Game(boards, seed).ghosts], [None] * 4)

    def test_reset_clears_the_hold(self):
        ghost = game_at(all_spawns()[0]).ghosts[0]
        ghost.reset()
        self.assertIsNone(ghost.hold_tile)

    def test_a_dead_ghost_never_holds(self):
        ghost = game_at(all_spawns()[0]).ghosts[0]
        ghost.dead = True
        step_ghost(ghost, (13, 12))
        self.assertIsNone(ghost.hold_tile)

    def test_a_lost_life_ends_the_hold(self):
        g = game_at(all_spawns()[0], lives=2)
        for _ in range(100):
            g.tick()
            if g.died:
                break
        self.assertTrue(g.died)
        self.assertIsNone(g.ghosts[0].hold_tile)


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
