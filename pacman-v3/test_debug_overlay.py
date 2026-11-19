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


class TileRect(unittest.TestCase):
    def test_values(self):
        self.assertEqual(debug_overlay.tile_rect(0, 0), (0, 0, 26, 24))
        self.assertEqual(debug_overlay.tile_rect(14, 23), (364, 552, 26, 24))
        self.assertEqual(debug_overlay.tile_rect(27, 30), (702, 720, 26, 24))


class Draw(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pygame.init()
        cls.font = pygame.font.Font(None, 20)

    def test_every_direction_and_queue_combination(self):
        screen = pygame.Surface((758, 800))
        for direction in range(4):
            for queued in (None, 0, 1, 2, 3):
                debug_overlay.draw(screen, self.font, 364, 552, direction, queued)
                debug_overlay.draw(screen, self.font, 369, 551, direction, queued)

    def test_arguments_unchanged(self):
        screen = pygame.Surface((758, 800))
        args = (364, 552, 2, 3)
        debug_overlay.draw(screen, self.font, *args)
        self.assertEqual(args, (364, 552, 2, 3))
        self.assertEqual(screen.get_size(), (758, 800))

    def test_decision_tile_is_drawn_on_top_of_true_tile(self):
        # Centred on col 14 / row 23 moving right: both tiles are the same, so
        # the colour there must be the decision colour (yellow), not cyan.
        screen = pygame.Surface((758, 800))
        debug_overlay.draw(screen, self.font, 364, 552, 0, None)
        r, g, b, _ = screen.get_at((364 + 2, 552 + 2))
        self.assertGreater(r, b)
        # Pac-Man 2 px past the centre of col 14 heading right: true tile is
        # col 14 (cyan), decision tile is col 15 (yellow). Both tints must show.
        screen = pygame.Surface((758, 800))
        debug_overlay.draw(screen, self.font, 366, 552, 0, None)
        r, g, b, _ = screen.get_at((14 * 26 + 2, 23 * 24 + 2))
        self.assertGreater(b, r)                      # cyan: blue above red
        r, g, b, _ = screen.get_at((15 * 26 + 2, 23 * 24 + 2))
        self.assertGreater(r, b)                      # yellow: red above blue

    def test_tile_surface_is_cached(self):
        screen = pygame.Surface((758, 800))
        debug_overlay.draw(screen, self.font, 364, 552, 0, None)
        first = debug_overlay._cache["tile"]
        debug_overlay.draw(screen, self.font, 364, 552, 0, None)
        self.assertIs(debug_overlay._cache["tile"], first)
        self.assertTrue(first.get_flags() & pygame.SRCALPHA)


class TextFits(unittest.TestCase):
    def test_status_text_content(self):
        self.assertEqual(debug_overlay.status_text(364, 552, 0, None),
                         "tile 14,23 next 14,23 RIGHT q:-")
        self.assertEqual(debug_overlay.status_text(364, 552, 2, 3),
                         "tile 14,23 next 14,23 UP q:D")

    def test_widest_line_fits_between_score_and_lives(self):
        pygame.init()
        font = pygame.font.Font("freesansbold.ttf", 20)    # the game's font
        widest = 0
        for col in range(28):
            for row in range(31):
                x, y = col * 26 + 1, row * 24      # any pixel inside the tile will do
                for d in range(4):
                    for q in (None, 0, 1, 2, 3):
                        w = font.size(debug_overlay.status_text(x, y, d, q))[0]
                        widest = max(widest, w)
        x0 = debug_overlay.TEXT_POS[0]
        self.assertGreaterEqual(x0, 140)               # clear of the score (ends ~136)
        self.assertLessEqual(x0 + widest, 590)         # ends before the lives icons (x=600)


if __name__ == "__main__":
    unittest.main(verbosity=2)
