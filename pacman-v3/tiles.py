"""Tile <-> pixel helpers for Pac-Man's movement.

THE IDEA (read this first)
--------------------------
The game keeps Pac-Man's position in PIXELS (player_x, player_y) and moves him
2 px per frame, which is why movement looks smooth ("glidey").

The maze, however, is a grid of TILES (see board.py). To decide whether a turn
is allowed we need to translate between the two worlds. This module is that
translation layer, and nothing else: pure functions, no pygame, no globals.
Because it has no side effects it can be unit-tested (see test_tiles.py),
which the main game script cannot (importing it starts the game loop).

Three concepts:

  true tile           The tile that contains Pac-Man's centre point. This is
                      "where the game thinks he is" on the grid.

  aligned position    The pixel position at which Pac-Man is exactly centred
                      in a tile. Because he moves 2 px per frame and tiles are
                      26 x 24 px, he lands on an aligned position every 13
                      frames when moving sideways and every 12 when moving
                      vertically. These are the only moments a turn can be
                      performed cleanly.

  next decision tile  The tile whose centre Pac-Man has NOT reached yet along
                      his direction of travel. A turn requested now can only
                      happen when he arrives at that tile's centre, so that is
                      the tile we must check the turn against.

These helpers are used by movement.py, which game.py calls once per frame.
"""

# --- Constants that mirror pacmanGame.py ------------------------------------
# Window size and the tile size derived from it. These are the same formulas
# pacmanGame.py uses; they are repeated here so this module stands alone.
SCREEN_W = 758
SCREEN_H = 800
COLS = 28                          # tiles across
ROWS = 31                          # tiles down
TILE_W = (SCREEN_W - 30) // COLS   # 26 px
TILE_H = (SCREEN_H - 50) // ROWS   # 24 px

# pacmanGame.py computes Pac-Man's centre as (player_x + 13, player_y + 12)
# (that is the `center_x` / `center_y` in its main loop). Same numbers here.
CENTER_DX = 13
CENTER_DY = 12

# Direction codes. These are the same ints the game already uses for
# `direction`. (The comment on `valid_moves` in pacmanGame.py says "L,R,U,D",
# but the code treats 0 as RIGHT: `if direction == 0: player_x += 2`.)
RIGHT, LEFT, UP, DOWN = 0, 1, 2, 3

# One step in tile units for each direction: (d_col, d_row).
DELTA = {
    RIGHT: (1, 0),
    LEFT: (-1, 0),
    UP: (0, -1),
    DOWN: (0, 1),
}

OPPOSITE = {RIGHT: LEFT, LEFT: RIGHT, UP: DOWN, DOWN: UP}


# --- Pixel -> tile ----------------------------------------------------------
def true_tile(px, py):
    """Tile (col, row) containing the centre of a sprite whose top-left is (px, py).

    Columns wrap with % COLS because the game teleports Pac-Man through the
    side tunnel. Rows are clamped to the board so a bad value can never index
    outside the grid.
    """
    col = ((px + CENTER_DX) // TILE_W) % COLS
    row = (py + CENTER_DY) // TILE_H
    row = max(0, min(ROWS - 1, row))
    return col, row


def aligned_pixel(col, row):
    """Top-left pixel (x, y) at which Pac-Man is exactly centred in tile (col, row).

    Check: x = col*26 puts the centre at col*26 + 13, the middle of that
    column; y = row*24 puts it at row*24 + 12, the middle of that row.
    """
    return col * TILE_W, row * TILE_H


def next_decision_tile(px, py, direction):
    """The tile whose centre Pac-Man will reach next while travelling `direction`.

    Start from the true tile. If he is still BEFORE that tile's centre (along
    his direction of travel) the decision tile is the current one. If he has
    already PASSED its centre, the next centre he will reach belongs to the
    neighbouring tile ahead.
    """
    col, row = true_tile(px, py)
    ax, ay = aligned_pixel(col, row)

    if direction == RIGHT and px > ax:
        col += 1
    elif direction == LEFT and px < ax:
        col -= 1
    elif direction == DOWN and py > ay:
        row += 1
    elif direction == UP and py < ay:
        row -= 1

    return col % COLS, max(0, min(ROWS - 1, row))


# --- Tile -> tile -----------------------------------------------------------
def neighbour(tile, direction):
    """The tile one step from `tile` in `direction` (columns wrap, rows don't)."""
    col, row = tile
    d_col, d_row = DELTA[direction]
    return (col + d_col) % COLS, row + d_row


def is_open(board, walkable, tile):
    """True if Pac-Man may stand on `tile`.

    `board` is the maze grid (board.boards), indexed board[row][col].
    `walkable` is the list of tile codes he can walk on (pacmanGame.valid_path).
    """
    col, row = tile
    if not (0 <= row < ROWS):
        return False
    return board[row][col] in walkable


def can_turn(board, walkable, tile, direction):
    """Could Pac-Man leave `tile` heading `direction`? (Is the next tile open?)

    This is the question the queued-turn logic asks: "if I am at the centre of
    `tile`, is it legal to start moving `direction` from there?"
    """
    return is_open(board, walkable, neighbour(tile, direction))
