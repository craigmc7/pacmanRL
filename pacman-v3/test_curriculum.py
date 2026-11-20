"""Stage 6 slice B: observation and env under every curriculum stage (curriculum.py)."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
from gymnasium.utils.env_checker import check_env  # noqa: E402

from config import GameConfig  # noqa: E402
from curriculum import STAGES, make_env  # noqa: E402
import features  # noqa: E402
import tiles  # noqa: E402
from board import boards  # noqa: E402
from features import OBS_SIZE, MAX_DIST  # noqa: E402
from test_game_config import walk_distances  # noqa: E402

GHOSTS, PEL = 17, 12     # slices of the 60-float layout (see features.py)


def random_run(env, seed, max_steps=400):
    """Random legal agent; yields (obs, reward, terminated, truncated, info) after each step."""
    rng = np.random.default_rng(seed)
    env.reset(seed=seed)
    for _ in range(max_steps):
        out = env.step(int(rng.choice(np.flatnonzero(env.action_masks()))))
        yield out
        if out[2] or out[3]:
            return


def follow_pellet(env, seed):
    """Scripted agent: always take the first step of the shortest path to the nearest pellet
    (the observation says which). Returns the last (terminated, truncated, info)."""
    obs, _ = env.reset(seed=seed)
    while True:
        obs, r, term, trunc, info = env.step(int(np.argmax(obs[PEL:PEL + 4])))
        if term or trunc:
            return term, trunc, info


class CurriculumTest(unittest.TestCase):
    def test_unknown_stage_lists_names(self):
        with self.assertRaises(ValueError) as cm:
            make_env("nope")
        for name in STAGES:
            self.assertIn(name, str(cm.exception))

    def test_overrides_win(self):
        self.assertEqual(make_env("reach_target").max_frames, 1500)
        self.assertEqual(make_env("reach_target", max_frames=99).max_frames, 99)

    def test_config_kept_across_reset(self):
        env = make_env("one_ghost")
        env.reset(seed=1)
        env.reset(seed=2)
        self.assertEqual(env.game.config, STAGES["one_ghost"][0])
        self.assertEqual(len(env.game.ghosts), 1)

    def test_observation_valid_and_absent_ghosts_zero(self):
        for name, (config, _) in STAGES.items():
            with self.subTest(stage=name):
                env = make_env(name)
                n = config.num_ghosts
                for obs, *_ in random_run(env, 1, 200):
                    self.assertEqual(obs.shape, (OBS_SIZE,))
                    self.assertEqual(obs.dtype, np.float32)
                    self.assertTrue(env.observation_space.contains(obs))
                    # absent slots: all 10 numbers zero; present slots: one state flag set
                    self.assertFalse(obs[GHOSTS + 10 * n:GHOSTS + 40].any())
                    for i in range(n):
                        self.assertEqual(obs[GHOSTS + 10 * i + 6:GHOSTS + 10 * i + 10].sum(), 1.0)

    def test_lives_feature_scaled_by_config(self):
        obs, _ = make_env("reach_target").reset(seed=0)
        self.assertEqual(obs[59], 1.0)           # 1 of 1 life, not 1/3
        obs, _ = make_env("full_game").reset(seed=0)
        self.assertEqual(obs[59], 1.0)

    def test_single_mode_nearest_pellet_points_at_the_target(self):
        self.assertIsNone(make_env("full_game").reset(seed=4)[1]["target"])
        for seed in range(10):
            env = make_env("reach_target")
            _, info = env.reset(seed=seed)
            target = info["target"]
            col, row = target
            self.assertEqual(env.game.level[row][col], 7)
            self.assertEqual(env.game.pellets_left, 1)
            obs = env.observe()
            # Independent check: BFS from Pac-Man's tile gives the true distance to the target,
            # and the one pellet on the maze is the target, so the observation must match it.
            start = tiles.true_tile(env.game.player.x, env.game.player.y)
            dist = walk_distances(env.game.level, start)[target]
            self.assertGreater(dist, 0)
            self.assertAlmostEqual(float(obs[PEL + 4]), min(dist, MAX_DIST) / MAX_DIST, places=5)
            # The direction is the first step of a shortest path: one step closer to the target.
            self.assertEqual(obs[PEL:PEL + 4].sum(), 1.0)
            d = int(np.argmax(obs[PEL:PEL + 4]))
            self.assertEqual(d, features.nearest_pellet(env.game.level, start)[0])
            nxt = tiles.neighbour(start, d)
            self.assertEqual(walk_distances(env.game.level, nxt)[target], dist - 1)

    def test_check_env_each_stage(self):
        for name in STAGES:
            with self.subTest(stage=name):
                check_env(make_env(name, max_frames=300), skip_render_check=True)

    def test_same_seed_same_run_each_stage(self):
        def run(name):
            return [(o.tobytes(), r, t, tr, repr(i)) for o, r, t, tr, i in
                    random_run(make_env(name, max_frames=600), 7, 150)]
        for name in STAGES:
            with self.subTest(stage=name):
                self.assertEqual(run(name), run(name))

    def test_scripted_agent_wins_reach_target(self):
        for seed in range(10):
            term, trunc, info = follow_pellet(make_env("reach_target"), seed)
            self.assertTrue(term and not trunc, f"seed {seed}")
            self.assertIn("won", info["events"])
            self.assertEqual(info["reward_events"]["won"], 1)

    def test_scripted_agent_on_clear_pellets(self):
        # No ghosts, so the episode can only be won or time out; it must eat a lot of pellets.
        env = make_env("clear_pellets")
        first = env.reset(seed=0)[1]["pellets_left"]
        term, trunc, info = follow_pellet(env, 0)
        self.assertTrue(term or trunc)
        self.assertLess(info["pellets_left"], first // 2)

    def test_varied_stage_env_runs_with_legal_moves(self):
        env = make_env("clear_pellets_varied")
        self.assertEqual(env.max_frames, 7200)
        for seed in range(3):
            last = None
            for last in random_run(env, seed, 10_000):
                self.assertTrue(env.action_masks().any())
            if seed == 0:
                self.assertTrue(last[2] or last[3])
        self.assertEqual(STAGES["clear_pellets"][0], GameConfig(
            num_ghosts=0, lives=1, power_pellets=False, pellets="all"))   # untouched

    def test_ablation_presets_play_to_the_end_with_legal_moves(self):
        for name in ("clear_pellets_random_start", "clear_pellets_thinned"):
            with self.subTest(stage=name):
                env = make_env(name)
                self.assertEqual(env.max_frames, 7200)
                last = None
                for last in random_run(env, 0, 10_000):
                    self.assertTrue(env.action_masks().any())
                self.assertTrue(last[2] or last[3])

    def test_random_start_preset_varies_start_and_keeps_all_pellets(self):
        env = make_env("clear_pellets_random_start")
        total = sum(t in (7, 8) for row in boards for t in row)   # power pellets become normal ones
        starts = set()
        for seed in range(30):
            info = env.reset(seed=seed)[1]
            self.assertEqual(info["pellets_left"], total)
            starts.add(tiles.true_tile(env.game.player.x, env.game.player.y))
        self.assertGreater(len(starts), 10)

    def test_thinned_preset_normal_start_and_varying_fraction(self):
        env = make_env("clear_pellets_thinned")
        total = sum(t in (7, 8) for row in boards for t in row)
        fractions = set()
        for seed in range(30):
            info = env.reset(seed=seed)[1]
            self.assertEqual(tiles.true_tile(env.game.player.x, env.game.player.y), (14, 23))
            frac = info["pellets_left"] / total
            self.assertTrue(0.2 - 0.01 <= frac <= 1.0)
            fractions.add(round(frac, 2))
        self.assertGreater(len(fractions), 10)

    def test_one_ghost_no_power_config_and_power_pellets_are_normal(self):
        config, max_frames = STAGES["one_ghost_no_power"]
        self.assertEqual((config.num_ghosts, config.lives, config.power_pellets), (1, 3, False))
        self.assertEqual(max_frames, 7200)
        env = make_env("one_ghost_no_power")
        info = env.reset(seed=0)[1]
        total = sum(t in (7, 8) for row in boards for t in row)
        self.assertEqual(info["pellets_left"], total)          # power pellets still count as pellets
        self.assertFalse(any(t == 8 for row in env.game.level for t in row))   # none acts as power
        for _ in random_run(env, 0, 3000):
            self.assertFalse(env.game.power)                   # never a power state

    def test_random_agents_end_without_error(self):
        for name in ("one_ghost", "full_game"):
            with self.subTest(stage=name):
                env = make_env(name, max_frames=1500)
                last = None
                for last in random_run(env, 2, 10_000):
                    self.assertTrue(np.isfinite(last[1]))
                self.assertTrue(last[2] or last[3])

    def test_one_life_one_death_ends_episode(self):
        # reach_target has no ghosts, so use a deadly one-life game: 4 ghosts, 1 life.
        env = make_env("full_game", config=GameConfig(num_ghosts=4, lives=1))
        died = 0
        for seed in range(20):
            for obs, r, term, trunc, info in random_run(env, seed, 10_000):
                if info["reward_events"]["life_lost"]:
                    died += 1
                    self.assertTrue(term)                  # the one death ends the episode
                    self.assertEqual(info["reward_events"]["life_lost"], 1)   # penalty once
                    self.assertEqual(info["lives"], 0)
        self.assertGreater(died, 0)


if __name__ == "__main__":
    unittest.main()
