"""Throughput benchmark (a plain script, not a test): how fast does the pure game logic run?

Run from the repo root:  python pacman-v3/bench_throughput.py [ticks]
Prints Game.tick() frames/second, Game.reset(seed) resets/second, and a cProfile top 10 of
tick(). Numbers depend on the machine; compare runs on the same box only.
"""
import cProfile
import copy
import os
import pstats
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from board import boards  # noqa: E402
from game import Game  # noqa: E402


def run_ticks(game, n, rng):
    """n ticks with a random key press on ~1 frame in 10; reset when the episode ends."""
    episodes = 1
    for _ in range(n):
        presses = (rng.randrange(4),) if rng.random() < 0.1 else ()
        game.tick(presses)
        if game.game_over or game.won:
            game.reset(rng.randrange(1 << 30))
            episodes += 1
    return episodes


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 30000
    rng = random.Random(123)
    game = Game(copy.deepcopy(boards), seed=0)

    t0 = time.perf_counter()
    episodes = run_ticks(game, n, rng)
    dt = time.perf_counter() - t0
    print(f"tick:  {n} ticks in {dt:.2f} s = {n / dt:,.0f} frames/s ({episodes} episodes; "
          f"= {n / dt / 60:.0f}x real time at 60 fps)")

    m = 300
    t0 = time.perf_counter()
    for i in range(m):
        game.reset(i)
    dt = time.perf_counter() - t0
    print(f"reset: {m} resets in {dt:.3f} s = {m / dt:,.0f} resets/s")

    print("\ncProfile of tick (top 10 by cumulative time):")
    game = Game(copy.deepcopy(boards), seed=0)
    prof = cProfile.Profile()
    prof.enable()
    run_ticks(game, 10000, random.Random(123))
    prof.disable()
    pstats.Stats(prof).sort_stats("cumulative").print_stats(10)


if __name__ == "__main__":
    main()
