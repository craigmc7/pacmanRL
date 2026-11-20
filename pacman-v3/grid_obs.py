"""Grid observation: the agent SEES the maze as image-like planes. Pure: no pygame, no gymnasium.

`build_grid(game, initial_pellets)` returns float32 (NUM_CHANNELS, 31, 28), indexed
[channel, row, col] like board[row][col]. Everything is in [0, 1]. It only READS the game.

WHY: the 60-float vector (features.py) hands the agent a precomputed hint (nearest-pellet
direction and distance). Here there is NO such hint (no search, no distance, no direction to a
goal): the agent gets the raw layout and must learn to navigate itself (e.g. with a CNN).

Channels:
    0 walls            1 where Pac-Man cannot stand (anything not in ghosts.VALID_PATH; the
                       ghost gate counts as wall for him)
    1 pellets          1 on tiles holding a normal pellet (code 7)
    2 power pellets    1 on tiles holding a power pellet (code 8)
    3 Pac-Man          one 1.0 at the tile holding his centre (tiles.true_tile)
    4 dangerous ghosts 1 at each ghost that can hurt him (features._ghost_state: normal, or
                       still in the cage, which is harmless until it leaves)
    5 frightened       1 at each ghost he can eat
    6 eaten ghosts     1 at each eaten ghost (eyes going home)
    7 power left       constant plane: fraction of power time remaining (0 if no power)
    8 lives            constant plane: lives / config.lives
    9 heading          constant plane: Pac-Man's direction as 0, 1/3, 2/3, 1 (right, left, up,
                       down). Cheap, and the plane is just a scalar broadcast.
Two ghosts on one tile simply share the 1.0.
"""
import numpy as np

import tiles
from features import POWER_TICKS, _ghost_state
from ghosts import VALID_PATH
from tiles import COLS, ROWS

NUM_CHANNELS = 10
(CH_WALL, CH_PELLET, CH_POWER_PELLET, CH_PACMAN, CH_DANGER, CH_FRIGHTENED, CH_EATEN,
 CH_POWER_LEFT, CH_LIVES, CH_HEADING) = range(NUM_CHANNELS)
GRID_SHAPE = (NUM_CHANNELS, ROWS, COLS)


def build_grid(game, initial_pellets):
    # initial_pellets is unused (kept so the signature matches build_observation): a pellet
    # count would be redundant, the pellet planes already show what is left.
    grid = np.zeros(GRID_SHAPE, dtype=np.float32)
    for r, row in enumerate(game.level):
        for c, code in enumerate(row):
            if code not in VALID_PATH:
                grid[CH_WALL, r, c] = 1.0
            elif code == 7:
                grid[CH_PELLET, r, c] = 1.0
            elif code == 8:
                grid[CH_POWER_PELLET, r, c] = 1.0
    p = game.player
    col, row = tiles.true_tile(p.x, p.y)
    grid[CH_PACMAN, row, col] = 1.0
    for g in game.ghosts:
        # A ghost's centre is (x+12, y+11), one pixel left/up of Pac-Man's (x+13, y+12),
        # so shift by -1 and reuse true_tile (it wraps columns and clamps rows).
        gcol, grow = tiles.true_tile(g.x - 1, g.y - 1)
        eaten, _cage, frightened, _normal = _ghost_state(game, g)
        ch = CH_EATEN if eaten else CH_FRIGHTENED if frightened else CH_DANGER
        grid[ch, grow, gcol] = 1.0
    if game.power:
        grid[CH_POWER_LEFT] = min(1.0, max(0.0, (POWER_TICKS - game.powertimer) / POWER_TICKS))
    grid[CH_LIVES] = game.lives / game.config.lives
    if isinstance(p.direction, (int, np.integer)) and 0 <= p.direction <= 3:
        grid[CH_HEADING] = int(p.direction) / 3.0
    return grid
