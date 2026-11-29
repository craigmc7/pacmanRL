"""The game's logic for one frame, with no drawing and no pygame.

Why this exists (stage 2 of docs/rl-plan.md): pacmanGame.py used to mix drawing and logic
in one loop that starts on import, so none of it could be tested or run without a window.
Now `Game` owns ALL the state (Pac-Man, ghosts, maze, score, lives, power) and
`Game.tick()` runs exactly one frame of logic. pacmanGame.py just reads events, calls
tick(), and draws what the Game holds. An RL environment can later call tick() directly.

This is a straight move of the old loop body: the ORDER of steps inside tick() matters (the
ghosts share one random number stream, Pinky reads Pac-Man's direction before this frame's
key presses, ...) and the golden traces (test_golden_trace.py) prove it did not change.
"""
import collections
import copy
import random

import drills
import movement
import tiles
from tiles import TILE_W, TILE_H, SCREEN_W
from config import GameConfig
from ghosts import VALID_PATH, make_ghosts, overlaps
from player import Player

# random_start never puts Pac-Man within this many path steps of a ghost's starting tile.
GHOST_START_CLEARANCE = 8


def reachable_tiles(level, start):
    """All walkable tiles (ghosts.VALID_PATH) reachable from `start`, in a fixed order.
    Breadth-first search; the ghost gate (9), the cage behind it and the void are not walkable,
    so they never appear."""
    seen = {start}
    queue = collections.deque([start])
    while queue:
        cur = queue.popleft()
        for d in range(4):
            nxt = tiles.neighbour(cur, d)
            if nxt not in seen and tiles.is_open(level, VALID_PATH, nxt):
                seen.add(nxt)
                queue.append(nxt)
    return sorted(seen)


def tiles_within(level, starts, steps):
    """Tiles at most `steps` path steps from any tile in `starts`, as a ghost walks: the ghost
    gate (9) is open, so distances from inside the cage count the way out."""
    seen = set(starts)
    frontier = set(starts)
    for _ in range(steps):
        frontier = {nxt for cur in frontier for d in range(4)
                    for nxt in [tiles.neighbour(cur, d)]
                    if nxt not in seen and tiles.is_open(level, VALID_PATH + [9], nxt)}
        seen |= frontier
    return seen


class Game:
    """`board` is the maze (board[row][col]). The Game keeps a pristine deep copy of it and
    plays on ANOTHER copy (`self.level`), so pellets are eaten out of `self.level` only: the
    board you pass in and other Games built from it are never touched. `reset()` starts a
    fresh episode from the pristine copy."""

    def __init__(self, board, seed=None, config=None):
        # config=None means the defaults: the full, original game (see config.py).
        self.config = config if config is not None else GameConfig()
        self._pristine = copy.deepcopy(board)
        self.reset(seed)

    def reset(self, seed=None):
        """Back to the state of a brand-new Game. seed=None draws a fresh random seed."""
        self.level = copy.deepcopy(self._pristine)
        self.player = Player()
        # One private random stream for all ghosts: same seed, same game, whatever else uses
        # the global `random`. seed=None gives a different game every time.
        self.rng = random.Random(seed)
        # Ghosts hold a reference to the maze, so they are rebuilt on the NEW self.level.
        self.ghosts = make_ghosts(self.level, self.rng, self.config.num_ghosts)
        self.score = 0
        self.lives = self.config.lives
        self.power = False
        self.powertimer = 0
        self.ghostspeed = 2          # speed given to every ghost at the start of each frame
        self.numGhostsEaten = 0
        self.pelletsEaten = 0
        self.died = False            # True for the frame in which Pac-Man lost a life
        self.game_over = False       # terminal: set in the very frame lives reaches 0
        self.won = False             # terminal: set in the very frame the last pellet is eaten
        self._apply_curriculum()
        # Pellets (7) and power pellets (8) still on the maze; reaching 0 wins.
        self.pellets_left = sum(tile in (7, 8) for row in self.level for tile in row)

    def _apply_curriculum(self):
        """Edit the level COPY per self.config (never the pristine copy or the caller's board).

        Edits are IN PLACE: the ghosts already hold a reference to self.level."""
        if not self.config.power_pellets:
            # Still a pellet to eat (so "clear the maze" is unchanged), but worth 10 and no
            # power: pellet_score only starts power for scores above 10.
            for row in self.level:
                row[:] = [7 if t == 8 else t for t in row]
        if self.config.random_start:
            # Drawn AFTER make_ghosts and only in this mode (default random stream unchanged).
            # x = col*26, y = row*24 centres him in the tile, i.e. at a decision point. The
            # direction stays the default. Candidates are measured from the NORMAL start so
            # that every one of them is connected to the rest of the maze. Tiles close to a
            # ghost are left out, so no episode starts nearly caught (no ghosts: none left out).
            normal = tiles.true_tile(self.player.x, self.player.y)
            near = tiles_within(self.level, [(g.centerx // TILE_W, g.centery // TILE_H)
                                             for g in self.ghosts], GHOST_START_CLEARANCE)
            col, row = self.rng.choice(
                [t for t in reachable_tiles(self.level, normal) if t not in near])
            self.player.x, self.player.y = col * TILE_W, row * TILE_H
        keep_min = self.config.pellet_keep_min
        self.drill_spawn = None
        if self.config.drill is not None:
            # Drawn after make_ghosts and only in this mode, like the options above.
            spawn = drills.pick_spawn(self.rng, self.config.drill, self.config.drill_corridor)
            self.player.x, self.player.y = tiles.aligned_pixel(*spawn.pacman_tile)
            self.player.direction = spawn.direction
            ghost = self.ghosts[0]
            # The same formula puts a ghost exactly on the tile grid, which it needs to turn.
            ghost.x, ghost.y = tiles.aligned_pixel(*spawn.ghost_tile)
            ghost.direction = tiles.OPPOSITE[spawn.direction]
            ghost.refresh()          # centre, cage flag and open turns belong to the new position
            # Drill only: no turning off before the ghost gets to where Pac-Man started.
            ghost.hold_tile = spawn.pacman_tile
            self.drill_spawn = spawn
            keep_min = drills.PELLET_KEEP_MIN
        if keep_min < 1.0:
            # Keep a random fraction f ~ Uniform(m, 1) of the pellets, at least one, and none on
            # the start tile (so the episode cannot be won, or start with a free pellet, at frame 0).
            start = tiles.true_tile(self.player.x, self.player.y)
            pellets = [(c, r) for r, row in enumerate(self.level) for c, t in enumerate(row)
                       if t in (7, 8) and (c, r) != start]
            f = self.rng.uniform(keep_min, 1.0)
            keep = set(self.rng.sample(pellets, max(1, round(f * len(pellets)))))
            for c, r in pellets:
                if (c, r) not in keep:
                    self.level[r][c] = 0
            if self.level[start[1]][start[0]] in (7, 8):
                self.level[start[1]][start[0]] = 0
        if self.config.pellets == "single":
            # Keep one pellet as the target; the rest of the maze is cleared. The rng is drawn
            # here, AFTER make_ghosts and only in this mode, so default games keep the same
            # random stream. The start tile is excluded so the episode cannot win at frame 0.
            # NOTE: "single" removes ALL power pellets and makes the target a normal pellet
            # (code 7, worth 10), whatever config.power_pellets says.
            start = tiles.true_tile(self.player.x, self.player.y)
            candidates = [(c, r) for r, row in enumerate(self.level) for c, t in enumerate(row)
                          if t in (7, 8) and (c, r) != start]
            target = self.rng.choice(candidates)
            for row in self.level:
                row[:] = [0 if t in (7, 8) else t for t in row]
            self.level[target[1]][target[0]] = 7
            self.target = target
        else:
            self.target = None

    def pellet_score(self, center_x, center_y):
        """Eat the pellet on the tile under (center_x, center_y): 10 / 50 points, or 0."""
        scor = 0
        row, col = center_y // TILE_H, center_x // TILE_W
        tile = self.level[row][col]
        if tile == 7:
            self.level[row][col] = 0
            self.pellets_left -= 1
            scor += 10
        if tile == 8:
            self.level[row][col] = 0
            self.pellets_left -= 1
            scor += 50
        return scor

    def life_lost(self):
        """Back to the start: Pac-Man and all four ghosts (each ghost's spawn is in ghosts.py)."""
        self.player.reset()     # also drops a queued turn: it must not survive the respawn
        for ghost in self.ghosts:
            ghost.reset()

    def tick(self, presses=()):
        """Run one frame. `presses` are the arrow-key presses of this frame, as direction
        codes (0 right, 1 left, 2 up, 3 down), in order. After game over this does nothing,
        so the final state stays frozen for whoever reads it (e.g. an RL environment). The same
        goes once the game is won."""
        if self.game_over or self.won:
            return
        player = self.player
        temp_score = 0
        # Pac-Man's centre as of the start of the frame (x+13, y+12).
        center_x = player.x + (TILE_W // 2)
        center_y = player.y + (TILE_H // 2)
        # The ghosts persist between frames, but each frame starts by refreshing what the old
        # code recomputed when it re-created them: speed, centre, cage flag, open turns.
        for ghost in self.ghosts:
            ghost.speed = self.ghostspeed
            ghost.refresh()
        # Move each ghost in turn (order matters: they share the random number stream).
        # The returned direction is kept (dead_move can return one without setting it).
        for ghost in self.ghosts:
            ghost.direction = ghost.update(center_x, center_y, player.direction)
        if player.x < 0:
            player.x = SCREEN_W - 75
        if player.x > SCREEN_W - 75:
            player.x = 0
        # Key presses come AFTER the ghosts moved: Pinky reads player.direction above, so it
        # must still be the direction from before this frame's presses. An arrow key press
        # either changes direction now (reverse), queues a turn for the next junction, or
        # cancels a queued turn. The rules are in movement.press.
        for direction in presses:
            player.direction, player.queued_turn = movement.press(
                player.x, player.y, player.direction, player.queued_turn,
                direction, self.level, VALID_PATH)
        # Move 2 px (glides as before). A queued turn is taken only when he is
        # centred in a tile; if a wall is dead ahead he waits there. See movement.step.
        player.x, player.y, player.direction, player.queued_turn, moved = movement.step(
            player.x, player.y, player.direction, player.queued_turn, self.level, VALID_PATH)
        if moved:
            temp_score = self.pellet_score(center_x, center_y)
            self.score += temp_score
        if temp_score > 10:
            self.power = True
            for ghost in self.ghosts:
                ghost.box = False
            self.powertimer = 0
            self.numGhostsEaten = 0
            self.ghostspeed = 1
        # Ghost collisions, in blinky, pinky, inky, clyde order. The first lethal one wins.
        died = False
        for ghost in self.ghosts:
            hit = overlaps(ghost, center_x, center_y)
            if self.power:
                if not ghost.box:
                    if hit:
                        ghost.dead = True      # frightened and out of the cage: eaten
                elif hit:
                    died = True                # revived ghosts (box) are dangerous even during power
                    break
            elif hit:
                died = True                    # no power: any touch is lethal (dead ghosts included)
                break
        self.died = died
        if died:
            self.lives -= 1
            self.life_lost()
            # Quirks kept from the old code on purpose (golden traces depend on them):
            # the old code returned `powerTimer` (capital T), a typo for `powertimer`, so
            # powertimer is NOT reset on death; power and ghostspeed are.
            self.power = False
            self.ghostspeed = 2
            if self.lives == 0:
                self.game_over = True      # same frame as the fatal hit; lives never goes below 0
            elif self.pellets_left == 0:
                self.won = True            # non-fatal death on the last-pellet frame: still a win
            # Return here: the rest of the frame (the powertimer tick) is skipped.
            return
        if 0 < temp_score <= 10:
            self.pelletsEaten += 1
        if self.powertimer < 950:
            self.powertimer += 1
        else:
            self.ghostspeed = 2
            self.power = False
            self.powertimer = 0
        # Eating the last pellet wins in that very frame. The death branch above returns early,
        # so it sets won itself: a NON-fatal death on that frame still wins (died is also True);
        # a FATAL one (game over) never does. This check covers the frames without a death.
        if self.pellets_left == 0:
            self.won = True
