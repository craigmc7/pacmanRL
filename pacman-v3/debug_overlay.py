"""Debug overlay for the turning rules. OFF by default; F3 toggles it in the game.

DRAWING ONLY: every function takes plain values and returns nothing that the
game uses. It never changes game state, so switching it on cannot change how
the game plays (test_debug_overlay.py and test_game_play.py check that).

It shows two tiles, which are the two ideas from tiles.py:
  cyan   the true tile (the tile holding Pac-Man's centre)
  yellow the next decision tile (where a queued turn will be performed);
         drawn second, so it is on top when both are the same tile.
plus one line of text at the bottom of the window.

F3 (in the game) is the master switch. While it is on, the number keys switch
three VIEWS on and off (VIEW_KEYS); `views` is a dict {view name: bool}:
  player    the two tile highlights above + Pac-Man's data line
            (true tile, x, y, direction, next decision tile, queued turn)
  ghosts    a small label next to each ghost (name, tile, x, y, direction)
  hitboxes  the four red corner dots on each ghost (the old Ghost.draw dots)
The legend line at the bottom shows the keys and which views are on.
"""
import pygame

from tiles import SCREEN_W, TILE_W, TILE_H, true_tile, next_decision_tile

TRUE_COLOR = (0, 255, 255, 110)       # RGBA: translucent cyan
DECISION_COLOR = (255, 255, 0, 110)   # translucent yellow
DIRECTION_NAMES = {0: "RIGHT", 1: "LEFT", 2: "UP", 3: "DOWN"}

# number key -> view name, and which views start on (hitboxes are off).
VIEW_KEYS = {pygame.K_1: "player", pygame.K_2: "ghosts", pygame.K_3: "hitboxes"}
DEFAULT_VIEWS = {"player": True, "ghosts": True, "hitboxes": False}

# Bottom strip, between the score (drawn at x=10, y=760, ends near x=136) and
# the lives icons (drawn from x=600): two lines of small text, the player data
# line above the legend. test_debug_overlay measures the widest possible lines
# with the real font to prove they fit between the two.
TEXT_POS = (150, 756)
LEGEND_POS = (150, 777)
TEXT_SIZE = 16            # small font: the 20 px game font makes the player line too wide
MAZE_BOTTOM = 750         # ghost labels stay above the score/lives strip

_cache = {}   # holds ONE translucent tile-sized surface and ONE small font, made on first use


def tile_rect(col, row):
    """Pixel rectangle (x, y, w, h) of tile (col, row). Pure, no pygame needed."""
    return (col * TILE_W, row * TILE_H, TILE_W, TILE_H)


def _name(direction):
    return "-" if direction is None else DIRECTION_NAMES.get(direction, str(direction))


def ghost_tile(x, y):
    """The tile a ghost is in, by the ghost's OWN formula (pure).

    A ghost's centre is (x+12, y+11) (Ghost.__init__) and the ghost AI finds its
    tile as centre // tile size. Pac-Man's tiles.true_tile uses (+13, +12), so
    on a tile edge the two can differ by one tile: do not reuse true_tile here.
    """
    return ((x + 12) // TILE_W, (y + 11) // TILE_H)


def player_text(player_x, player_y, direction, queued_turn):
    """Pac-Man's data line (pure): true tile, x, y, direction, next decision tile, queued turn."""
    here = true_tile(player_x, player_y)
    ahead = next_decision_tile(player_x, player_y, direction)
    return (f"P tile {here[0]},{here[1]} xy {player_x},{player_y} {_name(direction)} "
            f"next {ahead[0]},{ahead[1]} q:{_name(queued_turn)[0]}")


def ghost_text(name, x, y, direction):
    """One ghost's label (pure): name, tile, x, y, direction."""
    col, row = ghost_tile(x, y)
    return f"{name} {col},{row} {x},{y} {_name(direction)}"


def legend_text(views):
    """The key legend with each view's state (pure)."""
    state = lambda name: "ON" if views[name] else "OFF"
    return (f"F3 debug | 1 player {state('player')} | 2 ghosts {state('ghosts')} "
            f"| 3 hitboxes {state('hitboxes')}")


def hitbox_dots(x, y):
    """The four red corner dots of a ghost at (x, y): exactly the old Ghost.draw dots (pure)."""
    return [(x, y), (x + TILE_W, y + TILE_H), (x + TILE_W, y), (x, y + TILE_H)]


def label_pos(x, y, width, height, prefer_right):
    """Where to put a ghost label of width x height (pure): beside the ghost,
    on the other side if it would leave the window, then clamped inside the
    window and above the score/lives strip."""
    lx = x + TILE_W + 2 if prefer_right else x - width - 2
    if lx < 0 or lx + width > SCREEN_W:
        lx = x - width - 2 if prefer_right else x + TILE_W + 2
    lx = max(0, min(lx, SCREEN_W - width))
    ly = max(0, min(y, MAZE_BOTTOM - height))
    return lx, ly


def _fill_tile(screen, tile, color):
    surface = _cache.get("tile")
    if surface is None:
        surface = _cache["tile"] = pygame.Surface((TILE_W, TILE_H), pygame.SRCALPHA)
    surface.fill(color)
    screen.blit(surface, tile_rect(*tile)[:2])


def draw(screen, views, player, ghosts):
    """Draw the overlay on `screen` (call only while debug is on). Reads, never changes, its arguments.

    views   {"player": bool, "ghosts": bool, "hitboxes": bool}
    player  (x, y, direction, queued_turn); queued_turn may be None
    ghosts  [(name, x, y, direction), ...]
    """
    font = _cache.get("font")
    if font is None:
        font = _cache["font"] = pygame.font.Font("freesansbold.ttf", TEXT_SIZE)
    if views["player"]:
        player_x, player_y, direction, queued_turn = player
        _fill_tile(screen, true_tile(player_x, player_y), TRUE_COLOR)
        _fill_tile(screen, next_decision_tile(player_x, player_y, direction), DECISION_COLOR)
        screen.blit(font.render(player_text(*player), True, "white"), TEXT_POS)
    if views["ghosts"]:
        for i, (name, x, y, direction) in enumerate(ghosts):
            label = font.render(ghost_text(name, x, y, direction), True, "white", "black")
            screen.blit(label, label_pos(x, y, label.get_width(), label.get_height(), i % 2 == 0))
    if views["hitboxes"]:
        for _, x, y, _ in ghosts:
            for dot in hitbox_dots(x, y):
                pygame.draw.circle(screen, "red", dot, 2)
    screen.blit(font.render(legend_text(views), True, "white"), LEGEND_POS)
