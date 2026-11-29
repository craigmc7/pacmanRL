"""Curriculum switches for the game logic (stage 6 of docs/rl-plan.md).

WHY: learning the full game from scratch is hard, so the RL agent is taught in steps. Each
step is the same Game with a few things switched off. The four curriculum stages are:

  1. Reach the target   num_ghosts=0, lives=1, pellets="single", power_pellets=False.
                        One pellet is left on the maze; eating it wins. This teaches
                        "navigate the maze to a goal" with nothing that can kill the agent.
  2. Clear the pellets  num_ghosts=0, lives=1, power_pellets=False (pellets="all"). Same
                        navigation, but it must plan a route that visits every pellet.
  3. One ghost          num_ghosts=1. Now it must also avoid danger.
  4. Full game          the defaults: 4 ghosts, 3 lives, power pellets, all pellets.

"Reach the target" needs no new goal code: the single target is an ordinary pellet, so
`pellets_left` starts at 1 and the existing win rule (win when the last pellet is eaten)
fires when Pac-Man reaches it.

The defaults reproduce the original game exactly (the golden traces prove it).
"""
from dataclasses import dataclass

from drills import CORRIDORS


@dataclass(frozen=True)
class GameConfig:
    num_ghosts: int = 4          # 0..4; the first n of blinky, pinky, inky, clyde
    lives: int = 3               # starting lives, >= 1
    power_pellets: bool = True   # False: power pellets become normal pellets
    # "all" or "single" (one randomly placed target pellet). "single" removes ALL power pellets
    # and makes the target a normal pellet, whatever power_pellets says.
    pellets: str = "all"
    # Varied starts (opt-in, "all" stages only), so the agent practises more than the one fixed
    # board: True = Pac-Man starts on a random reachable walkable tile (away from the ghosts, see
    # game.GHOST_START_CLEARANCE); a value m < 1 keeps a random fraction Uniform(m, 1) of the
    # pellets (at least one, never on the start tile).
    random_start: bool = False
    pellet_keep_min: float = 1.0
    # Corridor drills (opt-in, see drills.py): "train" or "test" starts every episode head-on with
    # one ghost in a corridor of that set. drill_corridor forces one corridor (for measuring).
    # Only the START is a drill (the ghost holds its line until it reaches Pac-Man's start tile):
    # after a lost life (lives > 1) all go back to the normal spawns and behaviour.
    drill: str = None
    drill_corridor: int = None

    def __post_init__(self):
        if not isinstance(self.num_ghosts, int) or not 0 <= self.num_ghosts <= 4:
            raise ValueError(f"num_ghosts must be an int in 0..4, got {self.num_ghosts!r}")
        if not isinstance(self.lives, int) or self.lives < 1:
            raise ValueError(f"lives must be an int >= 1, got {self.lives!r}")
        if self.pellets not in ("all", "single"):
            raise ValueError(f"pellets must be 'all' or 'single', got {self.pellets!r}")
        if not isinstance(self.random_start, bool):
            raise ValueError(f"random_start must be a bool, got {self.random_start!r}")
        if (isinstance(self.pellet_keep_min, bool) or not isinstance(self.pellet_keep_min, (int, float))
                or not 0 < self.pellet_keep_min <= 1):
            raise ValueError(f"pellet_keep_min must be a number in (0, 1], got {self.pellet_keep_min!r}")
        if self.random_start or self.pellet_keep_min != 1.0:
            if self.pellets != "all":
                raise ValueError("random_start / pellet_keep_min need pellets == 'all'")
        if self.drill not in (None, "train", "test"):
            raise ValueError(f"drill must be None, 'train' or 'test', got {self.drill!r}")
        if self.drill_corridor is not None:
            if self.drill is None:
                raise ValueError("drill_corridor needs drill")
            if type(self.drill_corridor) is not int or self.drill_corridor not in CORRIDORS:
                raise ValueError(f"drill_corridor must be an int in 1..{len(CORRIDORS)}, "
                                 f"got {self.drill_corridor!r}")
        if self.drill is not None:
            if self.num_ghosts != 1 or self.pellets != "all":
                raise ValueError("drill needs num_ghosts == 1 and pellets == 'all'")
            if self.random_start or self.pellet_keep_min != 1.0:
                # A drill places Pac-Man and thins the pellets itself.
                raise ValueError("drill excludes random_start / pellet_keep_min")
