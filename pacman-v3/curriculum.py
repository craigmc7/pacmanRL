"""The four curriculum stages of docs/rl-plan.md (stage 6), ready to use.

WHY: each stage is the same game with a few things switched off (see config.py). Training
starts at 'reach_target' and moves on once the agent is good enough.

PLACEHOLDERS: the max_frames values and the env's REWARDS are first guesses. Stage 7 of the plan
calibrates them; change them here and in pacman_env.REWARDS, not in the callers.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import GameConfig  # noqa: E402
from pacman_env import PacmanEnv  # noqa: E402

# name -> (GameConfig, suggested max_frames). Dicts keep insertion order: easiest first.
STAGES = {
    "reach_target":  (GameConfig(num_ghosts=0, lives=1, power_pellets=False, pellets="single"), 1500),
    "clear_pellets": (GameConfig(num_ghosts=0, lives=1, power_pellets=False, pellets="all"), 7200),
    # Training-only variant of clear_pellets: random start tile and 20-100% of the pellets, so
    # late-game states (few, far-away pellets) get practised. Judge on plain clear_pellets.
    "clear_pellets_varied": (GameConfig(num_ghosts=0, lives=1, power_pellets=False, pellets="all",
                                        random_start=True, pellet_keep_min=0.2), 7200),
    # Ablation of clear_pellets_varied: each option alone, to see which one does the work.
    "clear_pellets_random_start": (GameConfig(num_ghosts=0, lives=1, power_pellets=False, pellets="all",
                                              random_start=True, pellet_keep_min=1.0), 7200),
    "clear_pellets_thinned": (GameConfig(num_ghosts=0, lives=1, power_pellets=False, pellets="all",
                                         random_start=False, pellet_keep_min=0.2), 7200),
    # Between clear_pellets and one_ghost: the ghost is always dangerous and there is no frightened
    # state, so the agent learns plain avoidance first. Power pellets are normal pellets (+1).
    "one_ghost_no_power": (GameConfig(num_ghosts=1, lives=3, power_pellets=False, pellets="all"), 7200),
    # Training variant of one_ghost_no_power: random start (away from the ghost) and 20-100% of
    # the pellets.
    "one_ghost_no_power_varied": (GameConfig(num_ghosts=1, lives=3, power_pellets=False, pellets="all",
                                             random_start=True, pellet_keep_min=0.2), 7200),
    # Short head-on ghost encounters (drills.py): train on 18 corridors, test on 5 held-out ones.
    "corridor_drill": (GameConfig(num_ghosts=1, lives=1, power_pellets=False, pellets="all",
                                  drill="train"), 300),
    "corridor_drill_test": (GameConfig(num_ghosts=1, lives=1, power_pellets=False, pellets="all",
                                       drill="test"), 300),
    "one_ghost":     (GameConfig(num_ghosts=1, lives=3, power_pellets=True, pellets="all"), 7200),
    "full_game":     (GameConfig(num_ghosts=4, lives=3, power_pellets=True, pellets="all"), 7200),
}


def make_env(stage_name, **overrides):
    """PacmanEnv for a stage. Keyword overrides (max_frames, seed, rewards, ...) win over the
    stage's suggestions."""
    if stage_name not in STAGES:
        raise ValueError(f"unknown stage {stage_name!r}; choose from {list(STAGES)}")
    config, max_frames = STAGES[stage_name]
    kwargs = {"max_frames": max_frames, "config": config}
    kwargs.update(overrides)
    return PacmanEnv(**kwargs)
