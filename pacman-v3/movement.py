"""Pac-Man's turning rules: what happens when the player presses an arrow key.

Builds on tiles.py. Pure functions again: state goes in, new state comes out,
no pygame, no globals. That is what makes the rules testable without playing.

THE STATE
---------
Besides his pixel position (x, y) and `direction`, Pac-Man now carries a
`queued` turn: either None, or a direction (0..3) he will take when he next
reaches the centre of a tile. The queue lets the player press a turn a little
BEFORE the junction instead of having to hit one exact frame.

THE RULES  (assume he is currently moving RIGHT)
-----------------------------------------------
  press RIGHT  (same as now)          queue cleared, keep going
  press LEFT   (reverse)              reverse immediately, queue cleared
  press UP or DOWN (a turn)           ALWAYS queued, open or not (replacing any
                                      older queue); he keeps going meanwhile
                                      (except a press just past a junction,
                                      which turns at once; see press)

The queue is PERSISTENT: a turn that is not possible yet stays queued, and
`step` performs it at the first junction where it IS open (it may never be,
e.g. he runs into a wall; that is fine). Junctions where it is blocked do not
spend it. The newest press wins, and pressing the way he is going or the
reverse clears it. There is no timeout, so a stale turn can fire later at an
unexpected junction. Performing it is `step`'s job (below).
"""
from tiles import (
    DELTA, DOWN, LEFT, OPPOSITE, RIGHT, UP,
    aligned_pixel, can_turn, next_decision_tile, true_tile,
)

SPEED = 2   # pixels per frame. Divides both tile sizes (26 and 24) evenly, so
            # he lands exactly on every tile centre; see tiles.py.

CORNER_TOLERANCE = 6   # px. A turn pressed up to this far PAST a junction's
                       # centre is still accepted (3 frames at 2 px/frame).
                       # Set to 0 to switch the forgiveness off.


def _just_passed_centre(x, y, direction):
    """True if he is within CORNER_TOLERANCE px beyond the centre of his tile,
    measured along his direction of travel, and is on the corridor's centre line."""
    col, row = true_tile(x, y)
    ax, ay = aligned_pixel(col, row)
    if direction == RIGHT:
        over, on_lane = x - ax, y == ay
    elif direction == LEFT:
        over, on_lane = ax - x, y == ay
    elif direction == DOWN:
        over, on_lane = y - ay, x == ax
    else:  # UP
        over, on_lane = ay - y, x == ax
    return on_lane and 0 < over <= CORNER_TOLERANCE


def press(x, y, direction, queued, key, board, walkable):
    """Apply one arrow-key press. Returns the new (direction, queued).

    x, y       Pac-Man's pixel position (top-left of his sprite)
    direction  the way he is moving now (0 right, 1 left, 2 up, 3 down)
    queued     a turn already waiting (a direction) or None
    key        the direction the player just pressed
    board      the maze grid, board[row][col]
    walkable   tile codes he can walk on
    """
    # Pressing the way you are already going: you changed your mind about any
    # queued turn, so drop it. (If a wall is ahead he simply stays stopped.)
    if key == direction:
        return direction, None

    # Reversing is always allowed, right now, even mid-corridor: the tile he
    # just came from is open by definition. It also cancels any queued turn.
    if key == OPPOSITE[direction]:
        return key, None

    # Otherwise it is a turn (left/right of his travel).
    #
    # FORGIVENESS: if he only just passed the centre of the tile he is in
    # (within CORNER_TOLERANCE px) and that tile has the opening, take the turn
    # NOW instead of making the player wait for the next junction. `step` then
    # eases him sideways onto the new lane over the next frames.
    if _just_passed_centre(x, y, direction) and can_turn(
            board, walkable, true_tile(x, y), key):
        return key, None

    # Otherwise queue it, open or not, replacing whatever was queued. `step`
    # performs it at the first junction where it is open.
    return direction, key


def recheck_held(x, y, direction, queued, held_key, held_tile, board, walkable):
    """Make a HELD key behave like it was pressed again at each new junction.

    With the persistent queue, `press` never rejects a turn (it queues it), so
    a held key just re-queues the same turn: this re-check is now redundant and
    is kept only until it is removed in the next commit.

    held_key   the arrow still held down, or None
    held_tile  the decision tile we last judged the held key against
    Returns (direction, queued, held_tile).
    """
    if held_key is None:
        return direction, queued, held_tile
    tile = next_decision_tile(x, y, direction)
    if tile == held_tile:
        return direction, queued, held_tile        # nothing new to judge
    direction, queued = press(x, y, direction, queued, held_key, board, walkable)
    return direction, queued, tile


def step(x, y, direction, queued, board, walkable):
    """Advance Pac-Man by one frame. Returns (x, y, direction, queued, moved).

    Movement stays in pixels (SPEED per frame), so it glides. The only thing
    that is tile-aware is WHEN he may change direction: exactly when he is
    centred in a tile (a "decision point"). At a decision point:

      1. If a turn is queued and it is open from this tile, take it and clear
         the queue. If it is not open here, the queue is left as it is.
      2. If the way ahead is a wall he waits here (moved=False).
      3. Otherwise he carries on.

    Between decision points nothing about his direction changes (except a
    reverse, which `press` handles instantly), so he always ends up exactly
    centred in the corridor he turns into.
    """
    col, row = true_tile(x, y)
    if (x, y) == aligned_pixel(col, row):          # a decision point
        if queued is not None:
            if can_turn(board, walkable, (col, row), queued):
                direction = queued
                queued = None
        if not can_turn(board, walkable, (col, row), direction):
            return x, y, direction, queued, False   # wall ahead: wait here

    d_col, d_row = DELTA[direction]
    nx, ny = x + d_col * SPEED, y + d_row * SPEED

    # After a forgiven (late) turn he is a few px off the centre line of the
    # corridor he turned into. Slide him back onto it, SPEED px per frame,
    # while he keeps moving forward: a short diagonal, so no visible jump.
    ax, ay = aligned_pixel(col, row)
    if d_col == 0 and x != ax:           # travelling up/down: centre line is x == ax
        nx = x + (SPEED if ax > x else -SPEED)
    elif d_row == 0 and y != ay:         # travelling left/right: centre line is y == ay
        ny = y + (SPEED if ay > y else -SPEED)
    return nx, ny, direction, queued, True
