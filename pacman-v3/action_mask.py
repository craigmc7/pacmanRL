"""Action mask for the RL environment (stage 5 of docs/rl-plan.md). Pure: no pygame, no gymnasium.

WHY a mask. At a decision point (Pac-Man centred in a tile) some of the 4 actions are pointless:
the owner decided that running into a wall to stop is NOT a valid move. So an action d is legal
exactly when the neighbouring tile in direction d is open for Pac-Man. That includes reversing
(the tile he came from is open) and "keep going" (legal only if no wall is ahead). Ghost gate (9)
and void ('-') are closed, because ghosts.VALID_PATH leaves them out: the same walkability list
the game itself uses, so the mask can never disagree with movement.step.

The mask describes a decision point (Pac-Man centred). After a truncation at max_frames he may
be mid-corridor; the episode is over then and the mask is not used.

The mask depends only on his tile, not on his direction. It is never all-False: every open tile
on this board has at least one open neighbour (a test checks every open tile).
"""
import numpy as np

from ghosts import VALID_PATH
from tiles import is_open, neighbour, true_tile


def legal_actions(game):
    """bool array of shape (4,): index = direction code (0 right, 1 left, 2 up, 3 down).
    Read-only: it never changes `game`."""
    tile = true_tile(game.player.x, game.player.y)
    return np.array([is_open(game.level, VALID_PATH, neighbour(tile, d)) for d in range(4)],
                    dtype=bool)
