"""Tests for player.py. Run from the repo root: python pacman-v3/test_player.py"""
import unittest

from player import Player


class PlayerTest(unittest.TestCase):
    def test_starts_centred_heading_right_with_nothing_queued(self):
        p = Player()
        self.assertEqual((p.x, p.y, p.direction, p.queued_turn), (364, 552, 0, None))

    def test_reset_restores_the_start(self):
        p = Player()
        p.x, p.y, p.direction, p.queued_turn = 100, 24, 2, 1
        p.reset()
        self.assertEqual((p.x, p.y, p.direction, p.queued_turn), (364, 552, 0, None))


if __name__ == "__main__":
    unittest.main()
