"""Corridor drills: short head-on ghost encounters in hand-picked corridors. Pure, no pygame.

WHY: in a normal episode the agent meets the ghost rarely and in all sorts of situations, so
dodging is learned slowly. A drill starts every episode a few tiles away from a ghost that is
coming straight at Pac-Man. Some corridors are held out of training, to test whether the
agent learned to dodge rather than learned the particular places.

This module only says WHERE things start; game.py puts them there.
"""
from dataclasses import dataclass

import tiles
from ghosts import VALID_PATH

# The owner's numbered corridors: (col, row) of both end tiles, inclusive. All straight.
CORRIDORS = {
    1: ((1, 1), (12, 1)),     2: ((15, 1), (26, 1)),    3: ((1, 1), (1, 8)),
    4: ((26, 1), (26, 8)),    5: ((1, 5), (9, 5)),      6: ((9, 5), (18, 5)),
    7: ((18, 5), (26, 5)),    8: ((6, 8), (6, 14)),     9: ((6, 14), (6, 20)),
    10: ((21, 8), (21, 14)),  11: ((21, 14), (21, 20)), 12: ((9, 11), (18, 11)),
    13: ((9, 17), (18, 17)),  14: ((9, 11), (9, 20)),   15: ((18, 11), (18, 20)),
    16: ((1, 20), (12, 20)),  17: ((15, 20), (26, 20)), 18: ((6, 23), (12, 23)),
    19: ((15, 23), (21, 23)), 20: ((1, 29), (12, 29)),  21: ((15, 29), (26, 29)),
    22: ((6, 20), (6, 26)),   23: ((21, 20), (21, 26)),
}
HELD_OUT = (3, 4, 13, 20, 21)                       # never drawn in training
SPLITS = {"train": tuple(n for n in CORRIDORS if n not in HELD_OUT), "test": HELD_OUT}

MIN_GAP, MAX_GAP = 4, 8     # tiles between Pac-Man and the ghost at the start
PELLET_KEEP_MIN = 0.2       # a drill keeps a random Uniform(this, 1) fraction of the pellets


@dataclass(frozen=True)
class Spawn:
    corridor: int
    pacman_tile: tuple      # an end tile of the corridor
    ghost_tile: tuple       # `gap` tiles further along
    direction: int          # Pac-Man faces the ghost; the ghost faces the opposite way
    gap: int


def corridor_tiles(number):
    """The corridor's tiles in order, from its first end to its second."""
    (c0, r0), (c1, r1) = CORRIDORS[number]
    return [(c, r) for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)]


def head_on_gaps(level, path):
    """Gaps (in tiles, from path[0]) at which a ghost is sure to set off towards path[0].

    WHY not every gap: a wandering ghost standing exactly on a tile picks a random open
    direction other than reversing (ghosts.Ghost._random_turn). On a tile with a side
    opening it may leave the corridor on frame 1 and there is no encounter. So only tiles
    with no side opening are allowed. (It may still turn off at a LATER junction: that is
    ordinary ghost behaviour, which drills do not change.)
    """
    (c0, r0), (c1, r1) = path[0], path[1]
    sides = (tiles.UP, tiles.DOWN) if r0 == r1 else (tiles.RIGHT, tiles.LEFT)
    return [g for g in range(MIN_GAP, min(MAX_GAP, len(path) - 1) + 1)
            if not any(tiles.can_turn(level, VALID_PATH, path[g], d) for d in sides)]


def pick_spawn(level, rng, split, corridor=None):
    """A random drill start: corridor (uniform over the split, unless forced), which end
    Pac-Man starts at, and the gap. `rng` is a random.Random."""
    if corridor is None:
        corridor = rng.choice(SPLITS[split])
    path = corridor_tiles(corridor)
    if rng.random() < 0.5:
        path.reverse()                  # mirrored: Pac-Man starts at the other end
    gap = rng.choice(head_on_gaps(level, path))
    (c0, r0), (c1, r1) = path[0], path[1]
    direction = next(d for d, step in tiles.DELTA.items() if step == (c1 - c0, r1 - r0))
    return Spawn(corridor, path[0], path[gap], direction, gap)
