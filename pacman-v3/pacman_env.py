"""Gymnasium environment around Game (stage 5 of docs/rl-plan.md). No pygame, no drawing.

SLICE 1 = step/reset plumbing and frame skipping. SLICE 2 = the real observation (features.py).
The reward is still 0; rewards and the action mask come later.
"""
import os
import sys

import gymnasium as gym
import numpy as np
from gymnasium import spaces

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from board import boards  # noqa: E402
from features import OBS_SIZE, build_observation  # noqa: E402
from game import Game  # noqa: E402


class PacmanEnv(gym.Env):
    """One agent step = `frame_skip` game frames. Actions: 0 right, 1 left, 2 up, 3 down."""

    metadata = {"render_modes": []}

    def __init__(self, frame_skip=4, max_frames=7200, seed=None):
        super().__init__()
        if frame_skip < 1:
            raise ValueError("frame_skip must be >= 1")
        self.frame_skip = frame_skip
        self.max_frames = max_frames     # truncation limit, counted in GAME frames
        self.game = Game(boards)         # Game deep-copies the board: boards is never touched
        self.frames = 0
        self._initial_pellets = self.game.pellets_left   # denominator of the pellets-left feature
        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(OBS_SIZE,), dtype=np.float32)
        self._initial_seed = seed

    def observe(self):
        return build_observation(self.game, self._initial_pellets)

    def _info(self):
        g = self.game
        return {"frames": self.frames, "score": g.score, "lives": g.lives,
                "pellets_left": g.pellets_left}

    def reset(self, seed=None, options=None):
        if seed is None and self._initial_seed is not None and self._np_random is None:
            seed = self._initial_seed    # constructor seed applies to the first reset only
        super().reset(seed=seed)
        # Ghosts use Game's own random stream, so draw its seed from Gymnasium's generator:
        # reset(seed=s) then fixes the whole run, and later unseeded resets stay reproducible.
        game_seed = int(self.np_random.integers(0, 2**31 - 1))
        self.game.reset(game_seed)
        self.frames = 0
        self._initial_pellets = self.game.pellets_left
        return self.observe(), self._info()

    def step(self, action):
        game = self.game
        for i in range(self.frame_skip):
            # The key press happens on the FIRST frame only (a key press is an event, not a
            # held key); the other frames just keep moving.
            game.tick((int(action),) if i == 0 else ())
            self.frames += 1
            if game.game_over or game.won:
                break                    # the final state is frozen: stop counting frames
        terminated = game.game_over or game.won
        truncated = self.frames >= self.max_frames and not terminated
        return self.observe(), 0.0, terminated, truncated, self._info()
