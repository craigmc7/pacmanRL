"""Evaluate the baseline agents on the four curriculum stages and print one table per stage.

    python pacman-v3/run_baselines.py [--episodes N]

WHY: the numbers calibrate REWARDS and max_frames (stage 7 of docs/rl-plan.md) and are the
bar a trained agent must beat. Episode i uses seed i, so reruns print the same table.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import baselines  # noqa: E402
import curriculum  # noqa: E402

COLUMNS = (("mean_return", "ret"), ("std_return", "std"), ("min_return", "min"),
           ("max_return", "max"), ("win_rate", "win"), ("game_over_rate", "dead"),
           ("truncation_rate", "trunc"), ("mean_pellet_fraction", "pellets"),
           ("mean_ghosts_eaten", "ghosts"), ("mean_steps", "steps"), ("mean_frames", "frames"),
           ("p95_frames", "p95fr"))


# clear_pellets_varied is a training-only variant of clear_pellets; the table stays at 4 stages.
TABLE_STAGES = [s for s in curriculum.STAGES if s != "clear_pellets_varied"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--episodes", type=int, default=100)
    args = parser.parse_args(argv)
    for stage in TABLE_STAGES:
        print(f"\n== {stage} ({args.episodes} episodes) ==")
        print(f"{'agent':<14}" + "".join(f"{label:>9}" for _, label in COLUMNS))
        for name, agent in baselines.AGENTS.items():
            s = baselines.evaluate(stage, agent, args.episodes)["summary"]
            print(f"{name:<14}" + "".join(f"{s[key]:>9.2f}" for key, _ in COLUMNS))


if __name__ == "__main__":
    main()
