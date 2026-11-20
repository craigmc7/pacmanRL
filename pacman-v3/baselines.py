"""Baseline agents and an evaluator for the RL environment (stage 7a of docs/rl-plan.md).

WHY: before training anything we need numbers a learner must beat, and numbers to judge the
reward scale and max_frames. Agents are plain functions `act(obs, mask, rng) -> int`, where
obs is the 60-float observation, mask the bool (4,) legal-action mask and rng a
numpy Generator. They read nothing but obs and mask, like a trained agent would.
No pygame here.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import curriculum  # noqa: E402
from features import (OBS_DIR, OBS_PELLET_DIR, OBS_GHOST0, GHOST_SLOT, G_DX, G_DY,  # noqa: E402
                      G_STATE_NORMAL, DX_SCALE, DY_SCALE)
from tiles import TILE_W, TILE_H, true_tile  # noqa: E402

# Directions: 0 right, 1 left, 2 up, 3 down. Reverse of d is d ^ 1 (0<->1, 2<->3).
MOVES = ((TILE_W, 0), (-TILE_W, 0), (0, -TILE_H), (0, TILE_H))   # pixel step of one tile


def random_legal(obs, mask, rng):
    """Uniform over the legal actions."""
    return int(rng.choice(np.flatnonzero(mask)))


def _fallback(obs, mask, rng, allowed=None):
    """Random legal action (from `allowed` if given), preferring not to reverse."""
    ok = np.flatnonzero(mask if allowed is None else allowed)
    if len(ok) == 0:
        ok = np.flatnonzero(mask)
    current = int(np.argmax(obs[OBS_DIR])) if obs[OBS_DIR].any() else None
    forward = [d for d in ok if current is None or d != (current ^ 1)]
    return int(rng.choice(forward if forward else ok))


def greedy_pellet(obs, mask, rng):
    """Follow the observation's nearest-pellet first step if legal, else wander (no reversing
    unless it is the only way)."""
    if obs[OBS_PELLET_DIR].any():
        d = int(np.argmax(obs[OBS_PELLET_DIR]))
        if mask[d]:
            return d
    return _fallback(obs, mask, rng)


def _dangerous_ghost_offsets(obs):
    """Pixel offsets (dx, dy) from Pac-Man's centre to every dangerous ('normal') ghost.
    Absent ghosts are all zeros, so their normal flag is 0 and they are skipped."""
    out = []
    for i in range(4):
        base = OBS_GHOST0 + i * GHOST_SLOT
        if obs[base + G_STATE_NORMAL] == 1.0:
            out.append((obs[base + G_DX] * DX_SCALE, obs[base + G_DY] * DY_SCALE))
    return out


def greedy_flee(obs, mask, rng):
    """greedy_pellet, but never step to a tile within 2 tiles (Manhattan, in tile units) of a
    dangerous ghost. If the greedy move is unsafe, take a safe legal move (no reversing if
    avoidable); if none is safe, the move that maximises the distance to the nearest dangerous
    ghost. Frightened ghosts are ignored (no chasing). A baseline, not a solution: it only
    looks one tile ahead."""
    ghosts = _dangerous_ghost_offsets(obs)
    if not ghosts:
        return greedy_pellet(obs, mask, rng)

    def gap(d):
        """(pixel distance, Manhattan tiles) from the destination tile's centre to the nearest
        dangerous ghost. Pac-Man is centred, so the destination is one tile step away."""
        mx, my = MOVES[d]
        px = min(np.hypot(gx - mx, gy - my) for gx, gy in ghosts)
        tiles_away = min(abs(gx - mx) / TILE_W + abs(gy - my) / TILE_H for gx, gy in ghosts)
        return px, tiles_away

    if obs[OBS_PELLET_DIR].any():
        d = int(np.argmax(obs[OBS_PELLET_DIR]))
        if mask[d] and gap(d)[1] > 2:
            return d
    legal = np.flatnonzero(mask)
    safe = [d for d in legal if gap(d)[1] > 2]
    if safe:
        allowed = np.zeros(4, dtype=bool)
        allowed[safe] = True
        return _fallback(obs, mask, rng, allowed)
    return int(max(legal, key=lambda d: gap(d)[0]))   # nothing safe: run as far as possible


AGENTS = {"random_legal": random_legal, "greedy_pellet": greedy_pellet, "greedy_flee": greedy_flee}


def stall_fraction(tiles):
    """Fraction of decisions whose Pac-Man tile equals the tile two decisions earlier.
    `tiles` is the tile at the start and after every step. WHY: A-B-A-B (reversing every step)
    is the failure we saw in trained agents, and the return alone hides it. A healthy run
    almost never does this; a bouncing one does it on nearly every step."""
    if len(tiles) < 3:
        return 0.0
    return sum(tiles[k] == tiles[k - 2] for k in range(2, len(tiles))) / (len(tiles) - 2)


def evaluate(stage_name, agent, episodes, seed0=0, **env_overrides):
    """Play `episodes` full episodes on curriculum.make_env(stage_name); episode i uses
    reset(seed=seed0 + i) and an agent rng seeded the same, so the result is reproducible.
    Returns {"episodes": per-episode lists, "summary": stats}."""
    env = curriculum.make_env(stage_name, **env_overrides)
    keys = ("returns", "won", "game_over", "truncated", "steps", "frames",
            "pellet_fraction", "ghosts_eaten", "stall_frac")
    ep = {k: [] for k in keys}
    for i in range(episodes):
        rng = np.random.default_rng(seed0 + i)
        obs, info = env.reset(seed=seed0 + i)
        initial = info["pellets_left"]
        total, steps, eaten, events = 0.0, 0, 0, []
        player = env.unwrapped.game.player
        tiles = [true_tile(player.x, player.y)]
        terminated = truncated = False
        while not (terminated or truncated):
            obs, r, terminated, truncated, info = env.step(agent(obs, env.action_masks(), rng))
            total += r
            steps += 1
            tiles.append(true_tile(player.x, player.y))
            eaten += info["reward_events"]["ghost_eaten"]
            events += info["events"]
        ep["returns"].append(total)
        ep["won"].append("won" in events)
        ep["game_over"].append("game_over" in events)
        ep["truncated"].append(bool(truncated))
        ep["steps"].append(steps)
        ep["frames"].append(info["frames"])
        ep["pellet_fraction"].append(1 - info["pellets_left"] / initial if initial else 1.0)
        ep["ghosts_eaten"].append(eaten)
        ep["stall_frac"].append(stall_fraction(tiles))
    r = np.asarray(ep["returns"])
    summary = {
        "mean_return": float(r.mean()), "std_return": float(r.std()),
        "min_return": float(r.min()), "max_return": float(r.max()),
        "win_rate": float(np.mean(ep["won"])), "game_over_rate": float(np.mean(ep["game_over"])),
        "truncation_rate": float(np.mean(ep["truncated"])),
        "mean_steps": float(np.mean(ep["steps"])), "mean_frames": float(np.mean(ep["frames"])),
        "p95_frames": float(np.percentile(ep["frames"], 95)),
        "mean_pellet_fraction": float(np.mean(ep["pellet_fraction"])),
        "mean_ghosts_eaten": float(np.mean(ep["ghosts_eaten"])),
        "stall_frac": float(np.mean(ep["stall_frac"])),
    }
    return {"episodes": ep, "summary": summary}
