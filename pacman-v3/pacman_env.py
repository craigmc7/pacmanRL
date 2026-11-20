"""Gymnasium environment around Game (stage 5 of docs/rl-plan.md). No pygame, no drawing.

SLICE 1 = step/reset plumbing. SLICE 2 = the real observation (features.py).
SLICE 3 = DECISION-POINT stepping (this file's step()). The action mask (action_mask.py) is in.
SLICE 5 = rewards (REWARDS below): event rewards summed over the frames of a step.

WHY decision points. The owner decided that the agent chooses only when Pac-Man is exactly
centred in a tile, and never queues a turn or reverses mid-corridor. So one env step is:
press the action ONCE on the first frame (at a tile centre a turn is taken at once), then tick
with no presses until he is centred in a tile again. Along an open corridor that is 13 frames
sideways (tiles are 26 px wide) or 12 vertically (24 px), at 2 px/frame. A step ends EARLY only on life lost (the respawn is a centre), game over or
win; a ghost eaten is recorded in info but the step still runs to the centre, so the agent
never acts mid-corridor. max_step_frames is a defensive guard only (steps are at most 13
frames; hitting it raises RuntimeError). The earlier frame-skip idea (a fixed
number of frames per step) is dropped: it could land mid-corridor and miss turn windows.
"""
import os
import sys

import gymnasium as gym
import numpy as np
from gymnasium import spaces

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from action_mask import legal_actions  # noqa: E402
from board import boards  # noqa: E402
from features import OBS_SIZE, build_observation  # noqa: E402
from game import Game  # noqa: E402
from grid_obs import GRID_SHAPE, build_grid  # noqa: E402
from tiles import aligned_pixel, true_tile  # noqa: E402


# Per-event rewards. A step's reward is the SUM over its frames, with no distance shaping
# (shaping can teach the agent to chase the shaping instead of the goal). Stage 7 of
# docs/rl-plan.md will calibrate these numbers; they are a first guess, kept in one place so the
# constructor's `rewards` dict can override them.
REWARDS = {
    "pellet": 1.0,          # a normal pellet (game score +10)
    "power_pellet": 2.0,    # a power pellet (game score +50)
    "ghost_eaten": 4.0,     # each ghost eaten
    "life_lost": -10.0,     # each life lost; game over is just the last one, so it counts once
    "won": 20.0,            # the last pellet eaten
}


def _centred(player):
    """True if Pac-Man is exactly centred in the tile that holds his centre."""
    return (player.x, player.y) == aligned_pixel(*true_tile(player.x, player.y))


class PacmanEnv(gym.Env):
    """One agent step = one move from a tile centre to the next. Actions: 0 right, 1 left,
    2 up, 3 down. info["step_frames"] = frames this step took; info["events"] = list of
    'life_lost', 'ghost_eaten', 'won', 'game_over' that happened during it;
    info["reward_events"] = counts of what was rewarded this step (REWARDS keys).

    ILLEGAL ACTIONS (see action_masks): step() does not crash. The key press is treated exactly
    as movement.press treats it: a turn into a wall is ignored (the env drops the queue), so
    Pac-Man simply carries on as if no key was pressed. That means he keeps going in his current
    direction if that is open, and stays put (a 1-frame step) if it is not. An illegal REVERSE
    is the exception: press always honours a reversal, so he turns round to face the wall and
    stands still."""

    metadata = {"render_modes": []}

    def __init__(self, max_frames=7200, max_step_frames=60, seed=None, rewards=None, config=None,
                 obs_mode="vector"):
        super().__init__()
        if obs_mode not in ("vector", "grid"):
            raise ValueError("obs_mode must be 'vector' or 'grid'")
        self.obs_mode = obs_mode         # 'vector': 60 floats (features.py); 'grid': planes (grid_obs.py)
        if max_step_frames < 1:
            raise ValueError("max_step_frames must be >= 1")
        self.rewards = dict(REWARDS)
        if rewards:
            unknown = set(rewards) - set(REWARDS)
            if unknown:
                raise ValueError(f"unknown reward keys: {sorted(unknown)}")
            self.rewards.update(rewards)
        self.max_frames = max_frames     # truncation limit, counted in GAME frames
        self.max_step_frames = max_step_frames   # safety cap on one step
        self.game = Game(boards, config=config)   # Game deep-copies the board: boards is never touched
        self.frames = 0
        self._step_frames = 0
        self._events = []
        self._reward_events = dict.fromkeys(REWARDS, 0)
        self._initial_pellets = self.game.pellets_left   # denominator of the pellets-left feature
        self.action_space = spaces.Discrete(4)
        if obs_mode == "grid":
            self.observation_space = spaces.Box(0.0, 1.0, shape=GRID_SHAPE, dtype=np.float32)
        else:
            self.observation_space = spaces.Box(-1.0, 1.0, shape=(OBS_SIZE,), dtype=np.float32)
        self._initial_seed = seed
        # Optional no-argument function called after EVERY game.tick inside step(). watch.py uses
        # it to draw each frame (step() runs up to 13 ticks, so drawing per step would look jumpy).
        self.frame_callback = None

    def observe(self):
        if self.obs_mode == "grid":
            return build_grid(self.game, self._initial_pellets)
        return build_observation(self.game, self._initial_pellets)

    def action_masks(self):
        """bool (4,): which actions are legal now. sb3-contrib's MaskablePPO calls this method
        by this exact name. It describes a DECISION POINT (Pac-Man centred). After a truncation at
        max_frames he may be mid-corridor, but the episode is over then, so that does not matter."""
        mask = legal_actions(self.game)
        # Safety net: an all-False mask would make masked sampling fail far from the cause.
        assert mask.any(), "action mask has no legal action"
        return mask

    def _info(self):
        g = self.game
        return {"frames": self.frames, "score": g.score, "lives": g.lives,
                "pellets_left": g.pellets_left, "step_frames": self._step_frames,
                "events": list(self._events), "reward_events": dict(self._reward_events),
                "target": g.target}   # (col, row) of the single target, None in "all" mode

    def reset(self, seed=None, options=None):
        if seed is None and self._initial_seed is not None and self._np_random is None:
            seed = self._initial_seed    # constructor seed applies to the first reset only
        super().reset(seed=seed)
        # Ghosts use Game's own random stream, so draw its seed from Gymnasium's generator:
        # reset(seed=s) then fixes the whole run, and later unseeded resets stay reproducible.
        game_seed = int(self.np_random.integers(0, 2**31 - 1))
        self.game.reset(game_seed)       # Pac-Man starts centred: already at a decision point
        self.frames = 0
        self._step_frames = 0
        self._events = []
        self._reward_events = dict.fromkeys(REWARDS, 0)
        self._initial_pellets = self.game.pellets_left
        return self.observe(), self._info()

    def step(self, action):
        game = self.game
        if game.game_over or game.won:
            # WHY: Game.tick is frozen after a terminal frame but its flags stay set, so running
            # the loop again would re-count the death penalty / win bonus and keep adding frames.
            # A step after termination is a caller bug; answer harmlessly with the frozen state.
            self._step_frames = 0
            self._events = []
            self._reward_events = dict.fromkeys(REWARDS, 0)
            return self.observe(), 0.0, True, False, self._info()
        player = game.player
        start = (player.x, player.y)     # a decision point (centred), by construction
        events = []
        counts = dict.fromkeys(REWARDS, 0)   # reward events seen in this step
        n = 0
        while True:
            # The key press happens on the FIRST frame only (a key press is an event, not a
            # held key); the other frames just keep moving.
            dead_before = [g.dead for g in game.ghosts]
            score_before = game.score
            game.tick((int(action),) if n == 0 else ())
            if self.frame_callback is not None:
                self.frame_callback()    # viewer hook (watch.py): once per game frame, no effect on results
            n += 1
            if n == 1:
                # A turn that was not open was queued by press(); drop it so it cannot fire at
                # a later centre: the agent decides at every centre and never queues.
                player.queued_turn = None
            # One frame can eat at most one tile (pellet_score reads a single tile), so the score
            # delta of a frame is 0, 10 (pellet) or 50 (power pellet): it identifies the tile.
            gained = game.score - score_before
            if gained == 10:
                counts["pellet"] += 1
            elif gained == 50:
                counts["power_pellet"] += 1
            elif gained != 0:
                raise RuntimeError(f"unexpected score gain {gained} in one frame (a bug)")
            eaten = sum(g.dead and not was for g, was in zip(game.ghosts, dead_before))
            if eaten:
                counts["ghost_eaten"] += eaten
                events.append("ghost_eaten")   # recorded only: the step goes on to the centre
            ends = False
            if game.died:
                events.append("life_lost")
                counts["life_lost"] += 1       # (game over is also a life lost: penalty once)
                # respawn is at the centre: a decision point
                ends = True
            if game.won:
                events.append("won")
                counts["won"] += 1
                ends = True
            if game.game_over:
                events.append("game_over")
                ends = True
            if ends:
                break                    # the final state is frozen / a fresh start
            if (player.x, player.y) == start and n == 1:
                break                    # a wall blocked him: he never moves, so decide again
            if _centred(player) and (player.x, player.y) != start:
                break                    # reached the next tile centre
            if self.frames + n >= self.max_frames:
                break                    # episode time limit (truncation, may be mid-corridor)
            if n >= self.max_step_frames:
                # WHY raise, not break: a normal step is <= 13 frames, so reaching this means a
                # bug. Silently ending off-centre would let the agent act mid-corridor and hide it.
                raise RuntimeError(
                    f"step ran {n} frames without reaching a tile centre (a bug)")
        self.frames += n
        self._step_frames = n
        self._events = events
        self._reward_events = counts
        reward = sum(self.rewards[k] * v for k, v in counts.items())
        terminated = game.game_over or game.won
        truncated = self.frames >= self.max_frames and not terminated
        return self.observe(), float(reward), terminated, truncated, self._info()
