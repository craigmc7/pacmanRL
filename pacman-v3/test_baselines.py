import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import baselines  # noqa: E402
import curriculum  # noqa: E402

SUMMARY_KEYS = {"mean_return", "std_return", "min_return", "max_return", "win_rate",
                "game_over_rate", "truncation_rate", "mean_steps", "mean_frames", "p95_frames",
                "mean_pellet_fraction", "mean_ghosts_eaten", "stall_frac"}


class TestBaselines(unittest.TestCase):
    def test_agents_always_legal(self):
        rng = np.random.default_rng(0)
        for stage in curriculum.STAGES:
            env = curriculum.make_env(stage)
            for name, agent in baselines.AGENTS.items():
                obs, _ = env.reset(seed=3)
                for _ in range(150):
                    mask = env.action_masks()
                    a = agent(obs, mask, rng)
                    self.assertTrue(mask[a], f"{name} on {stage} chose illegal {a}")
                    obs, _, term, trunc, _ = env.step(a)
                    if term or trunc:
                        break

    def test_evaluate_deterministic_and_keys(self):
        a = baselines.evaluate("one_ghost", baselines.greedy_flee, 3, max_frames=600)
        b = baselines.evaluate("one_ghost", baselines.greedy_flee, 3, max_frames=600)
        self.assertEqual(a, b)
        self.assertEqual(set(a["summary"]), SUMMARY_KEYS)
        self.assertEqual(len(a["episodes"]["returns"]), 3)

    def test_stall_frac_reverser_vs_forward(self):
        state = {"last": None}

        def reverser(obs, mask, rng):
            """Always step back where it came from when legal (A-B-A-B)."""
            back = None if state["last"] is None else state["last"] ^ 1
            a = back if back is not None and mask[back] else int(np.flatnonzero(mask)[0])
            state["last"] = a
            return a

        def never_reverses(obs, mask, rng):
            return baselines._fallback(obs, mask, rng)   # random legal, prefers not to reverse

        bounce = baselines.evaluate("clear_pellets", reverser, 1, max_frames=1500)
        self.assertGreater(bounce["summary"]["stall_frac"], 0.9)
        fwd = baselines.evaluate("clear_pellets", never_reverses, 2, max_frames=1500)
        self.assertLess(fwd["summary"]["stall_frac"], 0.15)

    def test_stall_fraction_helper(self):
        self.assertEqual(baselines.stall_fraction([1, 2, 1, 2, 1]), 1.0)
        self.assertEqual(baselines.stall_fraction([1, 2, 3, 4, 5]), 0.0)
        self.assertEqual(baselines.stall_fraction([1, 2]), 0.0)

    def test_random_legal_all_stages(self):
        for stage in curriculum.STAGES:
            s = baselines.evaluate(stage, baselines.random_legal, 1, max_frames=400)["summary"]
            self.assertEqual(set(s), SUMMARY_KEYS)

    def test_greedy_pellet_wins_reach_target(self):
        r = baselines.evaluate("reach_target", baselines.greedy_pellet, 20)
        self.assertEqual(r["summary"]["win_rate"], 1.0)

    def test_greedy_pellet_clears_most_pellets(self):
        r = baselines.evaluate("clear_pellets", baselines.greedy_pellet, 2)
        self.assertGreater(r["summary"]["mean_pellet_fraction"], 0.9)


if __name__ == "__main__":
    unittest.main()
