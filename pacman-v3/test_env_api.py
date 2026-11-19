"""Stage 5 done-criteria: Gymnasium API conformance, seeding, random-agent smoke test."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
from gymnasium.utils.env_checker import check_env  # noqa: E402

from pacman_env import PacmanEnv  # noqa: E402


def run(seed, steps, masked, max_frames=7200):
    """Play `steps` steps (resetting after each episode); return everything observable."""
    env = PacmanEnv(max_frames=max_frames)
    obs, info = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    out = [(obs.tobytes(), repr(info))]
    for _ in range(steps):
        if masked:
            action = int(rng.choice(np.flatnonzero(env.action_masks())))
        else:
            action = int(rng.integers(4))
        obs, r, term, trunc, info = env.step(action)
        out.append((obs.tobytes(), r, term, trunc, repr(info)))
        if term or trunc:
            obs, info = env.reset()
            out.append((obs.tobytes(), repr(info)))
    return out


class EnvApiTest(unittest.TestCase):
    def test_check_env(self):
        check_env(PacmanEnv(), skip_render_check=True)

    def test_same_seed_same_run(self):
        for masked in (False, True):
            self.assertEqual(run(5, 2000, masked), run(5, 2000, masked))

    def test_different_seed_differs(self):
        self.assertNotEqual(run(5, 500, True), run(6, 500, True))

    def test_random_legal_agent_plays_full_episodes(self):
        env = PacmanEnv(max_frames=1500)          # a small limit so some episodes truncate
        rng = np.random.default_rng(0)
        lengths = []
        for ep in range(5):
            obs, _ = env.reset(seed=ep)
            steps, done = 0, False
            while not done:
                mask = env.action_masks()
                self.assertEqual(mask.shape, (4,))
                self.assertEqual(mask.dtype, np.bool_)
                self.assertTrue(mask.any())
                obs, r, term, trunc, _ = env.step(int(rng.choice(np.flatnonzero(mask))))
                self.assertTrue(env.observation_space.contains(obs))
                self.assertTrue(np.isfinite(r))
                steps += 1
                done = term or trunc
            lengths.append(steps)
        print(f"  [episode lengths in steps: {lengths}]")
        self.assertTrue(all(n > 0 for n in lengths))


if __name__ == "__main__":
    unittest.main()
