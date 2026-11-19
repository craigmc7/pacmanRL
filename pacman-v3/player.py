"""Pac-Man's state, with no drawing and no pygame."""

# Pac-Man starts exactly centred in tile column 14 / row 23, heading right.
START_X, START_Y, START_DIRECTION = 364, 552, 0


class Player:
    """Position (sprite top-left pixel), direction (0 right, 1 left, 2 up, 3 down) and the
    queued turn (None = nothing queued; see movement.py)."""

    def __init__(self):
        self.reset()

    def reset(self):
        """Back to the start. A turn queued before dying must not survive the respawn."""
        self.x = START_X
        self.y = START_Y
        self.direction = START_DIRECTION
        self.queued_turn = None
