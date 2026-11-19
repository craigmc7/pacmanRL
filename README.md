# pacmanRL — game-only branch

This branch contains only the Pac-Man game. All reinforcement-learning
code was removed so the game can be understood and rebuilt step by step
(see the commit history: each commit explains what changed and why).

## Run
From the repo root (asset paths are relative to it):

    pip install -r pacman-v3/requirements.txt
    python pacman-v3/pacmanGame.py

Arrow keys move Pac-Man. 3 lives.

## Files
- `pacman-v3/pacmanGame.py` — the whole game: a single procedural script
  (module-level state, a `Ghost` class, one big `while run:` loop).
- `pacman-v3/board.py` — the maze as a 31x28 grid of tile codes
  (0 empty, 1/2 horizontal/vertical wall, 3-6 curves, 7 pellet,
  8 power pellet, 9 ghost gate, '-' void). `noPellets` is a variant that
  was used by the RL environment and is unused by the game.
- `pacman-v3/assets/` — sprites.

The original RL work is still on `main`.
