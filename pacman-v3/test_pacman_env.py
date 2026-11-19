"""Tests for pacman_env.py (slices 1-3). No pygame, no window."""
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

from board import boards  # noqa: E402
from game import Game  # noqa: E402
from pacman_env import REWARDS, PacmanEnv  # noqa: E402
from tiles import aligned_pixel, true_tile  # noqa: E402


def snapshot(game):
    p = game.player
    return (p.x, p.y, p.direction, game.score, game.lives,
            tuple((g.x, g.y) for g in game.ghosts))


def centred(game):
    p = game.player
    return (p.x, p.y) == aligned_pixel(*true_tile(p.x, p.y))


class PacmanEnvTest(unittest.TestCase):
    def test_max_step_frames_validation(self):
        with self.assertRaises(ValueError):
            PacmanEnv(max_step_frames=0)

    def test_spaces_and_reset(self):
        env = PacmanEnv()
        obs, info = env.reset(seed=0)
        self.assertEqual(obs.shape, (60,))
        self.assertEqual(obs.dtype, np.float32)
        self.assertTrue(env.observation_space.contains(obs))
        self.assertEqual(env.action_space.n, 4)
        self.assertEqual(info["frames"], 0)
        self.assertEqual(info["events"], [])
        self.assertTrue(centred(env.game))      # the first observation is a decision point

    def test_random_run_every_step_ends_centred(self):
        # WHY: this is the whole point of decision-point stepping. A step may only end off-centre
        # because of an event or the time limit (the step cap raises).
        env = PacmanEnv()
        env.reset(seed=1)
        rng = random.Random(1)
        total = 0
        for _ in range(3000):
            _, _, term, trunc, info = env.step(rng.randrange(4))
            total += info["step_frames"]
            self.assertEqual(info["frames"], total)
            self.assertLessEqual(info["step_frames"], 13)   # the guard (60) is never hit
            if "life_lost" not in info["events"] and not term and not trunc:
                self.assertTrue(centred(env.game))
            if term or trunc:
                env.reset()
                total = 0

    def test_corridor_steps_take_13_sideways_and_12_vertically(self):
        env = PacmanEnv()
        env.reset(seed=0)
        for _ in range(2):                       # the start row is a long open corridor
            _, _, _, _, info = env.step(0)
            self.assertEqual(info["step_frames"], 13)
        # Over a random run, every step that really moved one tile (no event, not blocked)
        # takes 13 frames sideways or 12 vertically: 12/13 are the only possible lengths.
        seen = set()
        rng = random.Random(0)
        for _ in range(2000):
            _, _, term, trunc, info = env.step(rng.randrange(4))
            if "life_lost" not in info["events"] and info["step_frames"] > 1:
                seen.add((env.game.player.direction in (2, 3), info["step_frames"]))
            if term or trunc:
                env.reset()
        self.assertEqual({f for vert, f in seen if vert}, {12})
        self.assertEqual({f for vert, f in seen if not vert}, {13})

    def test_blocked_move_returns_promptly(self):
        env = PacmanEnv()
        env.reset(seed=0)
        for _ in range(60):                      # walk right until a wall stops him
            _, _, _, _, info = env.step(0)
            if info["step_frames"] == 1:
                break
        self.assertEqual(info["step_frames"], 1)
        self.assertTrue(centred(env.game))
        before = (env.game.player.x, env.game.player.y)
        _, _, _, _, info = env.step(0)
        self.assertEqual(info["step_frames"], 1)
        self.assertEqual(before, (env.game.player.x, env.game.player.y))

    def test_blocked_turn_is_not_left_queued(self):
        # A turn into a wall is queued by movement.press; the env must drop it, or it would
        # fire at a later centre as a turn the agent never chose.
        env = PacmanEnv()
        env.reset(seed=0)
        rng = random.Random(4)
        for _ in range(300):
            _, _, term, trunc, _ = env.step(rng.randrange(4))
            self.assertIsNone(env.game.player.queued_turn)
            if term or trunc:
                env.reset()

    def test_life_lost_event(self):
        env = PacmanEnv()
        env.reset(seed=0)
        g = env.game
        g.ghosts[0].x, g.ghosts[0].y = g.player.x + 1, g.player.y + 1   # on top of him
        _, _, term, _, info = env.step(0)
        self.assertEqual(info["events"], ["life_lost"])
        self.assertEqual(info["lives"], 2)
        self.assertFalse(term)
        self.assertEqual(info["step_frames"], 1)

    def test_ghost_eaten_event(self):
        env = PacmanEnv()
        env.reset(seed=0)
        g = env.game
        g.power = True
        gh = g.ghosts[0]
        gh.x, gh.y = g.player.x + 1, g.player.y + 1
        _, _, term, _, info = env.step(0)
        self.assertEqual(info["events"], ["ghost_eaten"])
        self.assertTrue(gh.dead)
        self.assertFalse(term)
        self.assertEqual(info["step_frames"], 13)   # not cut short: runs on to the centre
        self.assertTrue(centred(env.game))

    def test_game_over_terminates(self):
        env = PacmanEnv()
        env.reset(seed=0)
        g = env.game
        g.lives = 1
        g.ghosts[0].x, g.ghosts[0].y = g.player.x + 1, g.player.y + 1
        _, _, terminated, truncated, info = env.step(0)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info["events"], ["life_lost", "game_over"])

    def test_win_event(self):
        env = PacmanEnv()
        env.reset(seed=0)
        g = env.game
        for r, row in enumerate(g.level):        # leave one pellet, just right of him
            for c, t in enumerate(row):
                if t in (7, 8):
                    g.level[r][c] = 0
        col, row = true_tile(g.player.x, g.player.y)
        g.level[row][col + 1] = 7
        g.pellets_left = 1
        _, _, terminated, _, info = env.step(0)
        self.assertTrue(terminated)
        self.assertEqual(info["events"], ["won"])

    def test_same_seed_same_trajectory(self):
        actions = [0, 2, 1, 3, 0, 0, 2, 1] * 30
        runs = []
        for _ in range(2):
            env = PacmanEnv()
            env.reset(seed=123)
            states = []
            for a in actions:
                _, _, _, _, info = env.step(a)
                states.append(snapshot(env.game) + (info["step_frames"], tuple(info["events"])))
            runs.append(states)
        self.assertEqual(runs[0], runs[1])

    def test_reset_reseeds_reproducibly(self):
        env = PacmanEnv()
        env.reset(seed=5)
        a = [env.game.rng.random() for _ in range(3)]
        env.reset(seed=5)
        self.assertEqual(a, [env.game.rng.random() for _ in range(3)])

    def test_truncation_at_max_frames(self):
        env = PacmanEnv(max_frames=20)
        env.reset(seed=0)
        _, _, terminated, truncated, _ = env.step(0)
        self.assertFalse(terminated or truncated)
        _, _, terminated, truncated, info = env.step(0)
        self.assertTrue(truncated)
        self.assertFalse(terminated)
        self.assertEqual(info["frames"], 20)

    def test_step_cap_raises(self):
        env = PacmanEnv(max_step_frames=5)
        env.reset(seed=0)
        # WHY: a normal step is <= 13 frames, so hitting the cap is a bug: it must raise
        # instead of silently handing the agent an off-centre state.
        with self.assertRaises(RuntimeError):
            env.step(0)

    def test_action_pressed_only_on_first_frame(self):
        env = PacmanEnv()
        env.reset(seed=9)
        ref = Game(boards)
        ref.reset(int(np.random.default_rng(9).integers(0, 2**31 - 1)))
        for action in (1, 2, 0, 3, 1):
            _, _, _, _, info = env.step(action)
            ref.tick((action,))
            ref.player.queued_turn = None        # the env drops an unused queued turn
            for _ in range(info["step_frames"] - 1):
                ref.tick(())
            self.assertEqual(snapshot(env.game), snapshot(ref))

    def test_info_keys(self):
        env = PacmanEnv()
        env.reset(seed=0)
        _, _, _, _, info = env.step(0)
        for key in ("frames", "score", "lives", "pellets_left", "step_frames", "events"):
            self.assertIn(key, info)


class RewardTest(unittest.TestCase):
    def fresh(self, **kw):
        env = PacmanEnv(**kw)
        env.reset(seed=0)
        col, row = true_tile(env.game.player.x, env.game.player.y)
        for c in (col, col + 1):                 # the two tiles of a one-tile move right
            if env.game.level[row][c] in (7, 8):
                env.game.level[row][c] = 0
                env.game.pellets_left -= 1
        return env, col, row

    def test_empty_step_gives_no_reward(self):
        env, _, _ = self.fresh()
        _, reward, _, _, info = env.step(0)
        self.assertEqual(reward, 0.0)
        self.assertEqual(sum(info["reward_events"].values()), 0)

    def test_pellet(self):
        env, col, row = self.fresh()
        env.game.level[row][col + 1] = 7
        env.game.pellets_left += 1
        _, reward, _, _, info = env.step(0)
        self.assertEqual(reward, REWARDS["pellet"])
        self.assertEqual(info["reward_events"]["pellet"], 1)
        self.assertEqual(env.game.score, 10)

    def test_power_pellet(self):
        env, col, row = self.fresh()
        env.game.level[row][col + 1] = 8
        env.game.pellets_left += 1
        _, reward, _, _, info = env.step(0)
        self.assertEqual(reward, REWARDS["power_pellet"])
        self.assertEqual(info["reward_events"]["power_pellet"], 1)
        self.assertEqual(env.game.score, 50)

    def test_ghost_eaten(self):
        env, _, _ = self.fresh()
        g = env.game
        g.power = True
        g.ghosts[0].x, g.ghosts[0].y = g.player.x + 1, g.player.y + 1
        _, reward, _, _, info = env.step(0)
        self.assertEqual(reward, REWARDS["ghost_eaten"])
        self.assertEqual(info["reward_events"]["ghost_eaten"], 1)

    def test_life_lost(self):
        env, _, _ = self.fresh()
        g = env.game
        g.ghosts[0].x, g.ghosts[0].y = g.player.x + 1, g.player.y + 1
        _, reward, term, _, _ = env.step(0)
        self.assertEqual(reward, REWARDS["life_lost"])
        self.assertFalse(term)

    def test_game_over_penalty_once_and_no_win(self):
        env, _, _ = self.fresh()
        g = env.game
        g.lives = 1
        g.ghosts[0].x, g.ghosts[0].y = g.player.x + 1, g.player.y + 1
        _, reward, term, _, info = env.step(0)
        self.assertTrue(term)
        self.assertEqual(reward, REWARDS["life_lost"])      # once, not doubled by game over
        self.assertEqual(info["reward_events"]["won"], 0)

    def test_win(self):
        env, col, row = self.fresh()
        g = env.game
        for r, line in enumerate(g.level):
            for c, t in enumerate(line):
                if t in (7, 8):
                    g.level[r][c] = 0
        g.level[row][col + 1] = 7
        g.pellets_left = 1
        _, reward, term, _, _ = env.step(0)
        self.assertTrue(term)
        self.assertEqual(reward, REWARDS["pellet"] + REWARDS["won"])

    def test_steps_after_game_over_and_win_are_inert(self):
        for kind in ("over", "won"):
            env, col, row = self.fresh()
            g = env.game
            if kind == "over":
                g.lives = 1
                g.ghosts[0].x, g.ghosts[0].y = g.player.x + 1, g.player.y + 1
            else:
                for r, line in enumerate(g.level):
                    for c, t in enumerate(line):
                        if t in (7, 8):
                            g.level[r][c] = 0
                g.level[row][col + 1] = 7
                g.pellets_left = 1
            env.step(0)
            frames = env.frames
            for _ in range(2):
                _, reward, term, trunc, info = env.step(0)
                self.assertEqual(reward, 0.0)
                self.assertTrue(term)
                self.assertFalse(trunc)
                self.assertEqual(info["events"], [])
                self.assertEqual(env.frames, frames)

    def test_death_frame_that_also_eats_a_pellet_counts_both(self):
        env, col, row = self.fresh()
        g = env.game
        g.level[row][col] = 7                    # the tile under his centre this frame
        g.pellets_left += 1
        g.ghosts[0].x, g.ghosts[0].y = g.player.x + 1, g.player.y + 1
        _, reward, _, _, info = env.step(0)
        self.assertEqual(info["reward_events"]["pellet"], 1)
        self.assertEqual(reward, REWARDS["pellet"] + REWARDS["life_lost"])

    def test_rewards_override(self):
        env, col, row = self.fresh(rewards={"pellet": 5.0})
        env.game.level[row][col + 1] = 7
        env.game.pellets_left += 1
        self.assertEqual(env.step(0)[1], 5.0)
        with self.assertRaises(ValueError):
            PacmanEnv(rewards={"bogus": 1.0})

    def run_episode(self, seed, steps=3000):
        env = PacmanEnv()
        env.reset(seed=seed)
        rng = random.Random(seed)
        rewards, totals, pellets_left0 = [], dict.fromkeys(REWARDS, 0), env.game.pellets_left
        for _ in range(steps):
            _, r, term, trunc, info = env.step(rng.randrange(4))
            rewards.append(r)
            for k, v in info["reward_events"].items():
                totals[k] += v
            if term or trunc:
                break
        return env, rewards, totals, pellets_left0

    def test_random_episode_total_matches_event_counts(self):
        env, rewards, totals, left0 = self.run_episode(7)
        self.assertGreater(totals["pellet"], 0)
        self.assertAlmostEqual(sum(rewards), sum(REWARDS[k] * v for k, v in totals.items()))
        # Independent cross-checks of the pellet counting: score and pellets_left only change
        # when a tile is eaten.
        self.assertEqual(env.game.score, 10 * totals["pellet"] + 50 * totals["power_pellet"])
        self.assertEqual(left0 - env.game.pellets_left, totals["pellet"] + totals["power_pellet"])
        self.assertEqual(totals["life_lost"], 3 - env.game.lives)

    def test_same_seed_same_rewards(self):
        self.assertEqual(self.run_episode(11)[1], self.run_episode(11)[1])


if __name__ == "__main__":
    unittest.main()
