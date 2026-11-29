"""Measure the corridor drills: death rate per corridor for three simple agents.

    python pacman-v3/run_drills.py [--episodes N]

WHY: before training on a drill we need to know that it produces an encounter at all. An agent
that just carries straight on should often die (it walks into the ghost); a corridor where it
survives teaches little. The greedy agents are the bars a learner has to beat. Episode i uses
seed i, so reruns print the same table.
"""
import argparse
import dataclasses
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import baselines  # noqa: E402
import curriculum  # noqa: E402
import drills  # noqa: E402
from features import OBS_DIR  # noqa: E402


def straight_on():
    """A fresh agent for ONE episode: press Pac-Man's start direction whenever it is legal,
    otherwise a random legal move that does not reverse (unless there is no other)."""
    start = None

    def act(obs, mask, rng):
        nonlocal start
        if start is None:
            start = int(np.argmax(obs[OBS_DIR]))
        return start if mask[start] else baselines._fallback(obs, mask, rng)

    return act


# name -> function returning a fresh agent (straight_on remembers its episode's start direction).
AGENTS = {
    "straight_on": straight_on,
    "greedy_pellet": lambda: baselines.greedy_pellet,
    "greedy_flee": lambda: baselines.greedy_flee,
}


def corridor_death_rates(corridor, episodes):
    """{agent name: fraction of episodes in which Pac-Man died} on one corridor."""
    config = dataclasses.replace(curriculum.STAGES["corridor_drill"][0], drill_corridor=corridor)
    rates = {}
    for name, make_agent in AGENTS.items():
        deaths = [baselines.evaluate("corridor_drill", make_agent(), 1, seed0=i,
                                     config=config)["episodes"]["game_over"][0]
                  for i in range(episodes)]
        rates[name] = sum(deaths) / episodes
    return rates


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--episodes", type=int, default=200)
    args = parser.parse_args(argv)
    if args.episodes < 1:
        parser.error("--episodes must be >= 1")
    print(f"death rate per corridor ({args.episodes} episodes)")
    print(f"{'corridor':>8}  {'set':<9}" + "".join(f"{name:>15}" for name in AGENTS))
    results = {}
    for n in drills.CORRIDORS:
        results[n] = corridor_death_rates(n, args.episodes)
        split = "held-out" if n in drills.HELD_OUT else "training"
        print(f"{n:>8}  {split:<9}" + "".join(f"{results[n][a]:>15.2f}" for a in AGENTS),
              flush=True)
    for split, label in (("train", "training"), ("test", "held-out")):
        means = (np.mean([results[n][a] for n in drills.SPLITS[split]]) for a in AGENTS)
        print(f"{'mean':>8}  {label:<9}" + "".join(f"{m:>15.2f}" for m in means))


if __name__ == "__main__":
    main()
