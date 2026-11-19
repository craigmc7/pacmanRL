"""The game logic must run with no pygame and no assets: a subprocess blocks pygame and runs
from an empty temp directory, so any pygame import or relative asset path would fail."""
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))

SNIPPET = """
import sys
sys.modules['pygame'] = None          # any 'import pygame' now raises ImportError
sys.path.insert(0, {here!r})
from board import boards
from game import Game
g = Game(boards, seed=1)
g.reset(2)
for i in range(500):
    g.tick((i % 4,) if i % 10 == 0 else ())
assert sys.modules.get('pygame') is None, 'pygame was loaded'
assert not any(m == 'pygame' or m.startswith('pygame.') for m in sys.modules
               if sys.modules[m] is not None), 'pygame submodule loaded'
print('ok')
"""


class Headless(unittest.TestCase):
    def test_logic_runs_without_pygame_or_assets(self):
        with tempfile.TemporaryDirectory() as tmp:   # cwd with no assets/ folder
            result = subprocess.run(
                [sys.executable, "-c", SNIPPET.format(here=HERE)],
                cwd=tmp, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("ok", result.stdout)


if __name__ == "__main__":
    unittest.main()
