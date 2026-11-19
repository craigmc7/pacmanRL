"""Debug overlay for the turning rules. OFF by default; F3 toggles it in the game.

DRAWING ONLY: every function takes plain values and returns nothing that the
game uses. It never changes game state, so switching it on cannot change how
the game plays (test_debug_overlay.py and test_game_play.py check that).

It shows two tiles, which are the two ideas from tiles.py:
  cyan   the true tile (the tile holding Pac-Man's centre)
  yellow the next decision tile (where a queued turn will be performed);
         drawn second, so it is on top when both are the same tile.
plus one line of text at the bottom of the window.
"""
import pygame

from tiles import TILE_W, TILE_H, true_tile, next_decision_tile

TRUE_COLOR = (0, 255, 255, 110)       # RGBA: translucent cyan
DECISION_COLOR = (255, 255, 0, 110)   # translucent yellow
DIRECTION_NAMES = {0: "RIGHT", 1: "LEFT", 2: "UP", 3: "DOWN"}

# Bottom strip, between the score (drawn at x=10, y=760, ends near x=136) and
# the lives icons (drawn from x=600). test_debug_overlay measures the widest
# possible line with the real font to prove it fits between the two.
TEXT_POS = (150, 765)

_cache = {}   # holds ONE translucent tile-sized surface, made on first use


def tile_rect(col, row):
    """Pixel rectangle (x, y, w, h) of tile (col, row). Pure, no pygame needed."""
    return (col * TILE_W, row * TILE_H, TILE_W, TILE_H)


def _name(direction):
    return "-" if direction is None else DIRECTION_NAMES.get(direction, str(direction))


def status_text(player_x, player_y, direction, queued_turn):
    """The one line of text (pure: no screen needed). The queued turn is one letter."""
    here = true_tile(player_x, player_y)
    ahead = next_decision_tile(player_x, player_y, direction)
    return (f"tile {here[0]},{here[1]} next {ahead[0]},{ahead[1]} "
            f"{_name(direction)} q:{_name(queued_turn)[0]}")


def _fill_tile(screen, tile, color):
    surface = _cache.get("tile")
    if surface is None:
        surface = _cache["tile"] = pygame.Surface((TILE_W, TILE_H), pygame.SRCALPHA)
    surface.fill(color)
    screen.blit(surface, tile_rect(*tile)[:2])


def draw(screen, font, player_x, player_y, direction, queued_turn):
    """Draw the overlay on `screen`. queued_turn may be None."""
    here = true_tile(player_x, player_y)
    ahead = next_decision_tile(player_x, player_y, direction)
    _fill_tile(screen, here, TRUE_COLOR)
    _fill_tile(screen, ahead, DECISION_COLOR)
    line = status_text(player_x, player_y, direction, queued_turn)
    screen.blit(font.render(line, True, "white"), TEXT_POS)
