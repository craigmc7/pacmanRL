"""Unit tests for debug_overlay.py (no game is started).

    python pacman-v3/test_debug_overlay.py
"""
import os
import sys
import unittest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pygame  # noqa: E402

import debug_overlay  # noqa: E402
from tiles import true_tile  # noqa: E402

ALL_ON = {"player": True, "ghosts": True, "hitboxes": True}
PLAYER_ONLY = {"player": True, "ghosts": False, "hitboxes": False}
NOTHING = {"player": False, "ghosts": False, "hitboxes": False}
GHOSTS = [("Blinky", 338, 264, 0), ("Pinky", 338, 312, 2), ("Inky", 364, 312, 2), ("Clyde", 364, 336, 2)]


class TileRect(unittest.TestCase):
    def test_values(self):
        self.assertEqual(debug_overlay.tile_rect(0, 0), (0, 0, 26, 24))
        self.assertEqual(debug_overlay.tile_rect(14, 23), (364, 552, 26, 24))
        self.assertEqual(debug_overlay.tile_rect(27, 30), (702, 720, 26, 24))


class Draw(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pygame.init()

    def test_every_direction_and_queue_and_view_combination(self):
        screen = pygame.Surface((758, 800))
        for direction in range(4):
            for queued in (None, 0, 1, 2, 3):
                for views in (ALL_ON, PLAYER_ONLY, NOTHING, {"player": False, "ghosts": True, "hitboxes": True}):
                    debug_overlay.draw(screen, views, (364, 552, direction, queued), GHOSTS)
                    debug_overlay.draw(screen, views, (369, 551, direction, queued), GHOSTS)

    def test_arguments_unchanged(self):
        screen = pygame.Surface((758, 800))
        views, player, ghosts = dict(ALL_ON), (364, 552, 2, 3), list(GHOSTS)
        debug_overlay.draw(screen, views, player, ghosts)
        self.assertEqual((views, player, ghosts), (ALL_ON, (364, 552, 2, 3), GHOSTS))
        self.assertEqual(screen.get_size(), (758, 800))

    def test_decision_tile_is_drawn_on_top_of_true_tile(self):
        # Centred on col 14 / row 23 moving right: both tiles are the same, so
        # the colour there must be the decision colour (yellow), not cyan.
        screen = pygame.Surface((758, 800))
        debug_overlay.draw(screen, PLAYER_ONLY, (364, 552, 0, None), [])
        r, g, b, _ = screen.get_at((364 + 2, 552 + 2))
        self.assertGreater(r, b)
        # Pac-Man 2 px past the centre of col 14 heading right: true tile is
        # col 14 (cyan), decision tile is col 15 (yellow). Both tints must show.
        screen = pygame.Surface((758, 800))
        debug_overlay.draw(screen, PLAYER_ONLY, (366, 552, 0, None), [])
        r, g, b, _ = screen.get_at((14 * 26 + 2, 23 * 24 + 2))
        self.assertGreater(b, r)                      # cyan: blue above red
        r, g, b, _ = screen.get_at((15 * 26 + 2, 23 * 24 + 2))
        self.assertGreater(r, b)                      # yellow: red above blue

    def test_player_view_off_draws_no_tile_highlights(self):
        screen = pygame.Surface((758, 800))
        debug_overlay.draw(screen, {"player": False, "ghosts": True, "hitboxes": False}, (364, 552, 0, None), [])
        self.assertEqual(tuple(screen.get_at((364 + 2, 552 + 2)))[:3], (0, 0, 0))

    def test_tile_surface_and_font_are_cached(self):
        screen = pygame.Surface((758, 800))
        debug_overlay.draw(screen, ALL_ON, (364, 552, 0, None), GHOSTS)
        tile, font = debug_overlay._cache["tile"], debug_overlay._cache["font"]
        debug_overlay.draw(screen, ALL_ON, (364, 552, 0, None), GHOSTS)
        self.assertIs(debug_overlay._cache["tile"], tile)
        self.assertIs(debug_overlay._cache["font"], font)
        self.assertTrue(tile.get_flags() & pygame.SRCALPHA)

    def test_hitbox_dots_are_red_at_the_old_positions_only_when_on(self):
        ghosts = [("Blinky", 100, 100, 0)]
        on, off = pygame.Surface((758, 800)), pygame.Surface((758, 800))
        debug_overlay.draw(on, {"player": False, "ghosts": False, "hitboxes": True}, (364, 552, 0, None), ghosts)
        debug_overlay.draw(off, NOTHING, (364, 552, 0, None), ghosts)
        for pos in ((100, 100), (126, 124), (126, 100), (100, 124)):
            self.assertEqual(tuple(on.get_at(pos))[:3], (255, 0, 0), pos)
            self.assertEqual(tuple(off.get_at(pos))[:3], (0, 0, 0), pos)

    def test_ghost_labels_are_drawn_only_when_the_ghosts_view_is_on(self):
        ghosts = [("Blinky", 338, 264, 0)]

        def lit(views):
            screen = pygame.Surface((758, 800))
            debug_overlay.draw(screen, views, (364, 552, 0, None), ghosts)
            return any(screen.get_at((x, y))[:3] != (0, 0, 0) for x in range(366, 560) for y in range(264, 280))
        self.assertTrue(lit({"player": False, "ghosts": True, "hitboxes": False}))
        self.assertFalse(lit(NOTHING))


class Pure(unittest.TestCase):
    def test_ghost_tile_uses_the_ghosts_own_centre(self):
        self.assertEqual(debug_overlay.ghost_tile(338, 264), (13, 11))   # centre (350, 275)
        # x=13: ghost centre 25 -> col 0, but Pac-Man's formula (+13 -> 26) gives col 1: they DIFFER.
        self.assertEqual(debug_overlay.ghost_tile(13, 0)[0], 0)
        self.assertEqual(true_tile(13, 0)[0], 1)
        # same on the y axis: y=12 -> ghost centre 23 -> row 0, Pac-Man's 24 -> row 1
        self.assertEqual(debug_overlay.ghost_tile(0, 12)[1], 0)
        self.assertEqual(true_tile(0, 12)[1], 1)
        self.assertEqual(debug_overlay.ghost_tile(14, 13), (1, 1))

    def test_player_text(self):
        self.assertEqual(debug_overlay.player_text(364, 552, 0, None),
                         "P tile 14,23 xy 364,552 RIGHT next 14,23 q:-")
        self.assertEqual(debug_overlay.player_text(364, 552, 2, 3),
                         "P tile 14,23 xy 364,552 UP next 14,23 q:D")

    def test_ghost_text(self):
        self.assertEqual(debug_overlay.ghost_text("Blinky", 338, 264, 0), "Blinky 13,11 338,264 RIGHT")
        self.assertEqual(debug_overlay.ghost_text("Clyde", 364, 336, 2), "Clyde 14,14 364,336 UP")

    def test_legend_text(self):
        self.assertEqual(debug_overlay.legend_text(debug_overlay.DEFAULT_VIEWS),
                         "F3 debug | 1 player ON | 2 ghosts ON | 3 hitboxes OFF")
        self.assertEqual(debug_overlay.legend_text(NOTHING),
                         "F3 debug | 1 player OFF | 2 ghosts OFF | 3 hitboxes OFF")

    def test_views_and_keys(self):
        self.assertEqual(debug_overlay.VIEW_KEYS,
                         {pygame.K_1: "player", pygame.K_2: "ghosts", pygame.K_3: "hitboxes"})
        self.assertEqual(debug_overlay.DEFAULT_VIEWS, {"player": True, "ghosts": True, "hitboxes": False})

    def test_hitbox_dots_match_the_old_ghost_draw_formula(self):
        tile_width, tile_height = (758 - 30) // 28, (800 - 50) // 31     # what pacmanGame.py had
        x, y = 338, 264
        old = [(x, y), (x + tile_width, y + tile_height), (x + tile_width, y), (x, y + tile_height)]
        self.assertEqual(debug_overlay.hitbox_dots(x, y), old)

    def test_label_pos_stays_inside_the_window_above_the_strip(self):
        w, h = 214, 17
        for x in range(0, 735, 7):
            for y in range(0, 745, 7):
                for right in (True, False):
                    lx, ly = debug_overlay.label_pos(x, y, w, h, right)
                    self.assertTrue(0 <= lx and lx + w <= 758, (x, y, right, lx))
                    self.assertTrue(0 <= ly and ly + h <= debug_overlay.MAZE_BOTTOM, (x, y, right, ly))
        self.assertEqual(debug_overlay.label_pos(100, 100, w, h, True), (128, 100))
        self.assertEqual(debug_overlay.label_pos(300, 100, w, h, False), (84, 100))
        self.assertEqual(debug_overlay.label_pos(700, 100, w, h, True), (484, 100))  # flipped to the left


class TextFits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pygame.init()
        cls.font = pygame.font.Font("freesansbold.ttf", debug_overlay.TEXT_SIZE)   # same font draw() uses

    def test_widest_player_line_fits_between_score_and_lives(self):
        widest = 0
        # every tile x direction x queued turn, with pixel offsets giving 1-, 2- and 3-digit x and y
        for col in range(28):
            for row in range(31):
                for dx, dy in ((1, 0), (12, 11), (25, 23)):
                    for d in range(4):
                        for q in (None, 0, 1, 2, 3):
                            line = debug_overlay.player_text(col * 26 + dx, row * 24 + dy, d, q)
                            widest = max(widest, self.font.size(line)[0])
        widest = max(widest, self.font.size("P tile 28,30 xy 700,744 RIGHT next 28,30 q:D")[0])
        self.assertGreaterEqual(debug_overlay.TEXT_POS[0], 140)        # clear of the score (ends ~136)
        self.assertLessEqual(debug_overlay.TEXT_POS[0] + widest, 590)  # before the lives icons (x=600)

    def test_widest_legend_fits_between_score_and_lives(self):
        widest = 0
        for p in (True, False):
            for g in (True, False):
                for h in (True, False):
                    line = debug_overlay.legend_text({"player": p, "ghosts": g, "hitboxes": h})
                    widest = max(widest, self.font.size(line)[0])
        self.assertGreaterEqual(debug_overlay.LEGEND_POS[0], 140)
        self.assertLessEqual(debug_overlay.LEGEND_POS[0] + widest, 590)

    def test_both_lines_fit_in_the_bottom_strip(self):
        h = self.font.get_height()
        self.assertGreaterEqual(debug_overlay.TEXT_POS[1], debug_overlay.MAZE_BOTTOM)
        self.assertGreaterEqual(debug_overlay.LEGEND_POS[1], debug_overlay.TEXT_POS[1] + h)
        self.assertLessEqual(debug_overlay.LEGEND_POS[1] + h, 800)

    def test_widest_ghost_label_fits_the_window(self):
        widest = 0
        for name in ("Blinky", "Pinky", "Inky", "Clyde"):
            for d in range(4):
                for x, y in ((0, 0), (700, 744), (338, 264), (99, 99), (100, 100)):
                    widest = max(widest, self.font.size(debug_overlay.ghost_text(name, x, y, d))[0])
        self.assertLess(widest, 758 // 2)    # leaves room beside a ghost on either side of the maze


if __name__ == "__main__":
    unittest.main(verbosity=2)
