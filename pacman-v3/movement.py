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
  press UP     (a turn) and it's open  UP is queued (replacing any older queue)
  press DOWN   (a turn) and it's wall  queue cleared, keep going

The newest press always wins, so the player can change their mind any time
until the turn is actually performed (performing it is `step`'s job, which
comes in the next commit).

"IS THE TURN OPEN?" is answered against the NEXT DECISION TILE (tiles.py): the
tile whose centre he reaches next. That is where the turn would actually
happen, so that is the tile whose neighbour must be free.
"""
from tiles import OPPOSITE, can_turn, next_decision_tile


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

    # Otherwise it is a turn (left/right of his travel). Check it against the
    # tile where it would really happen. If it is open, queue it (replacing
    # whatever was queued). If not, the player gave up the old plan for one
    # that is impossible: clear the queue and keep the current direction.
    tile = next_decision_tile(x, y, direction)
    if can_turn(board, walkable, tile, key):
        return direction, key
    return direction, None
