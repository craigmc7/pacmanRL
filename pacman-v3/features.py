"""Observation features for the RL environment (stage 5, slice 2). Pure: no pygame, no gymnasium.

`build_observation(game, initial_pellets)` turns the Game's state into 60 floats in [-1, 1].
It only READS the game (nothing is mutated) and depends only on the game state, never on
how the env steps, so the agent sees the same numbers for the same situation.

Layout (60 floats):
    2  Pac-Man's tile: col/27, row/30
    4  his direction, one-hot (0 right, 1 left, 2 up, 3 down)
    2  offset from his tile's centre: how far through the tile he is, in [-1, 1]
    4  open flags: can he walk into the neighbouring tile in each direction?
    5  nearest pellet: first step of a shortest path (one-hot, 4) + distance/30 (1)
   40  four ghost slots x 10: dx, dy, direction one-hot (4), state one-hot (4);
       slots of absent ghosts (config.num_ghosts < 4) are all zeros
    1  power remaining, 1 pellets left (fraction), 1 lives/starting lives

The queued turn is deliberately NOT a feature: the agent must not learn to queue turns.
"""
import collections

import numpy as np

import tiles
from ghosts import VALID_PATH
from tiles import RIGHT, LEFT, UP, DOWN, TILE_W, TILE_H, CENTER_DX, CENTER_DY

OBS_SIZE = 60
MAX_DIST = 30                      # nearest-pellet distances are capped here (then /30)
# Named slots of the 60-float vector (see the layout above), so agents need no magic numbers.
OBS_DIR = slice(2, 6)              # Pac-Man's direction, one-hot
OBS_OPEN = slice(8, 12)            # open flags, indexed by direction
OBS_PELLET_DIR = slice(12, 16)     # first step towards the nearest pellet, one-hot (zeros: none)
OBS_PELLET_DIST = 16
OBS_GHOST0 = 17                    # ghost i starts at OBS_GHOST0 + i * GHOST_SLOT
GHOST_SLOT = 10
G_DX, G_DY = 0, 1                  # offsets inside a ghost slot (scaled by DX_SCALE, DY_SCALE)
G_STATE_NORMAL = 9                 # slot offset of the "normal" flag (6 eaten, 7 cage, 8 frightened)
POWER_TICKS = 950                 # the game's power duration in frames (game.tick)
# Largest possible ghost-to-Pac-Man gap in pixels; used to scale dx, dy into about [-1, 1].
DX_SCALE, DY_SCALE = 728.0, 744.0


def nearest_pellet(level, tile):
    """Breadth-first search over tiles for the closest pellet (code 7 or 8).

    Returns (first_step_direction, distance): the direction (0..3) of the first move on a
    shortest path, and the number of moves. (None, 0) if `tile` itself holds a pellet;
    (None, None) if no pellet is reachable (none left). Walkable tiles are ghosts.VALID_PATH,
    so walls and the ghost gate (9) block the search. Unlike ghosts.bfs this keeps a parent
    map (not whole paths in the queue) and stops at the first pellet it dequeues.
    """
    if level[tile[1]][tile[0]] in (7, 8):
        return None, 0
    first = {tile: None}           # tile -> first-step direction used to reach it
    dist = {tile: 0}
    queue = collections.deque([tile])
    while queue:
        cur = queue.popleft()
        for d in (RIGHT, LEFT, UP, DOWN):
            nxt = tiles.neighbour(cur, d)
            if nxt in dist or not tiles.is_open(level, VALID_PATH, nxt):
                continue
            first[nxt] = d if cur == tile else first[cur]
            dist[nxt] = dist[cur] + 1
            if level[nxt[1]][nxt[0]] in (7, 8):
                return first[nxt], dist[nxt]
            queue.append(nxt)
    return None, None


def _one_hot(value, n=4):
    """n zeros with a 1 at `value`; all zeros if value is not 0..n-1 (never raises)."""
    out = [0.0] * n
    if isinstance(value, (int, np.integer)) and 0 <= value < n:
        out[int(value)] = 1.0
    return out


def ghost_state(game, ghost):
    """One-hot [eaten, in cage, frightened, normal], first match wins.

    - eaten: ghost.dead (heading home as eyes).
    - in cage: ghost.check_spawn(), the position test for the cage area. NOT ghost.box: box
      means "revived, dangerous even during power", so a boxed ghost outside the cage is
      correctly "normal". check_spawn() is recomputed from x, y (the cached ghost.spawn is
      only refreshed at the start of a tick).
    - frightened: power is on and the ghost is not boxed (it can be eaten).
    - normal: everything else.
    """
    if ghost.dead:
        return [1.0, 0.0, 0.0, 0.0]
    if ghost.check_spawn():
        return [0.0, 1.0, 0.0, 0.0]
    if game.power and not ghost.box:
        return [0.0, 0.0, 1.0, 0.0]
    return [0.0, 0.0, 0.0, 1.0]


_ghost_state = ghost_state      # old private name, kept as an alias


def build_observation(game, initial_pellets):
    p = game.player
    cx, cy = p.x + CENTER_DX, p.y + CENTER_DY
    col, row = tiles.true_tile(p.x, p.y)
    obs = [col / 27.0, row / 30.0]
    obs += _one_hot(p.direction)
    obs += [((cx % TILE_W) - TILE_W // 2) / (TILE_W // 2),
            ((cy % TILE_H) - TILE_H // 2) / (TILE_H // 2)]
    for d in (RIGHT, LEFT, UP, DOWN):
        obs.append(1.0 if tiles.is_open(game.level, VALID_PATH, tiles.neighbour((col, row), d)) else 0.0)
    step_dir, dist = nearest_pellet(game.level, (col, row))
    if dist is None:               # no pellet left: no direction, "very far"
        obs += [0.0] * 4 + [1.0]
    else:
        obs += _one_hot(step_dir) + [min(dist, MAX_DIST) / MAX_DIST]
    for ghost in game.ghosts:
        # Centres: ghost (x+12, y+11), Pac-Man (x+13, y+12), as the collision check uses them.
        obs.append((ghost.x + 12 - cx) / DX_SCALE)
        obs.append((ghost.y + 11 - cy) / DY_SCALE)
        obs += _one_hot(ghost.direction)
        obs += _ghost_state(game, ghost)
    # WHY zeros: curriculum stages have fewer than 4 ghosts. The vector keeps its 60 floats, and
    # a missing ghost is all zeros. Its state one-hot is then all zero, which no real ghost
    # produces (a real one always has exactly one 1), so the network can tell "absent" apart.
    obs += [0.0] * 10 * (4 - len(game.ghosts))
    obs.append((POWER_TICKS - game.powertimer) / POWER_TICKS if game.power else 0.0)
    obs.append(game.pellets_left / initial_pellets if initial_pellets else 0.0)
    obs.append(game.lives / game.config.lives)   # the 3 of the default game
    # Clip is a safety net (ghost wrap-around, odd states): the Box space promises [-1, 1].
    return np.clip(np.asarray(obs, dtype=np.float32), -1.0, 1.0)
