# pacmanRL — game-only branch

This branch contains only the Pac-Man game. All reinforcement-learning
code was removed so the game can be understood and rebuilt step by step
(see the commit history: each commit explains what changed and why).

This is an older milestone and is no longer developed. For the newest code, see
[`main`](https://github.com/craigmc7/pacmanRL/tree/main), whose README explains each branch.

## Run
From the repo root (asset paths are relative to it):

    pip install -r pacman-v3/requirements.txt
    python pacman-v3/pacmanGame.py

Arrow keys move Pac-Man. 3 lives. F3 toggles a debug overlay (off by default).

While the overlay is on, the number keys switch views (they do nothing when it
is off, and never affect the game):

- `1` player: his true tile and next decision tile, plus his true tile, x, y,
  direction, next decision tile and queued turn as text (on by default)
- `2` ghosts: a label by each ghost with name, tile, x, y and direction (on)
- `3` hitboxes: four red dots at the corners of each ghost's 26x24 box (off)

A legend at the bottom shows the keys and which views are on.

## How turning works
Pac-Man moves in pixels (2 px per frame, so he glides), but turns are decided
on the tile grid. Tiles are 26x24 px, so he lands exactly on a tile centre
every 13 frames sideways and every 12 vertically.

- Pressing an arrow:
  - the way you are going: clears any queued turn
  - the opposite way: reverses immediately
  - a turn (left or right of his direction): always queued, open or not
    (newest press wins)
- The queue is persistent: he keeps going straight, and the queued turn is
  performed at the first junction where it is open. Junctions where it is
  blocked do not use it up, so you can queue a turn from far away. It may
  never happen (he can hit a wall first), and there is no timeout, so an old
  queued turn can fire later at an unexpected junction.
- A turn pressed up to 6 px (3 frames) after a junction is still accepted
  (`CORNER_TOLERANCE` in `movement.py`; 0 switches it off).
- Collision with ghosts is still the per-frame pixel overlap check.

## Tests
Run from the repo root; no extra packages needed.

    python pacman-v3/test_tiles.py
    python pacman-v3/test_movement.py
    python pacman-v3/test_debug_overlay.py
    python pacman-v3/test_game_play.py

`test_game_play.py` plays the real `pacmanGame.py` headless with scripted key
presses (no window).

## Files
- `pacman-v3/pacmanGame.py` — the whole game: a single procedural script
  (module-level state, a `Ghost` class, one big `while run:` loop).
- `pacman-v3/tiles.py` / `movement.py` — tile helpers and the turning rules
  (pure functions, unit-tested).
- `pacman-v3/board.py` — the maze as a 31x28 grid of tile codes
  (0 empty, 1/2 horizontal/vertical wall, 3-6 curves, 7 pellet,
  8 power pellet, 9 ghost gate, '-' void). `noPellets` is a variant that
  was used by the RL environment and is unused by the game.
- `pacman-v3/assets/` — sprites.

The first RL attempt is on the `legacy-dqn` branch. The rebuilt game with the
current RL work is on `main`.
