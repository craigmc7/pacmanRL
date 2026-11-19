"""Train a MaskablePPO agent on one curriculum stage (stage 7b of docs/rl-plan.md).

    python pacman-v3/train.py --stage reach_target --timesteps 300000 --seed 0 --out runs/reach_target_s0
    python pacman-v3/train.py --load-and-eval runs/reach_target_s0/best.zip --stage reach_target --episodes 50

WHY MaskablePPO: the env publishes a legal-action mask (env.action_masks()); the masked policy
never samples a wall, so it does not waste steps learning what the mask already knows.
MaskablePPO finds `action_masks` on each env through the vec env by itself (no ActionMasker).

Output dir: config.json (all args), curve.csv (periodic evaluation), model.zip (final),
best.zip (best eval return). runs/ and *.zip are git-ignored.
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import curriculum  # noqa: E402
from baselines import evaluate  # noqa: E402
from pacman_env import REWARDS  # noqa: E402

from sb3_contrib import MaskablePPO  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv  # noqa: E402

EVAL_SEED0 = 1000   # evaluation seeds 1000+, training seeds are --seed + env index (small numbers)
CURVE_FIELDS = ["timesteps", "mean_return", "win_rate", "pellet_fraction", "mean_frames"]


def scaled_rewards(scale):
    """REWARDS * scale, same keys. WHY: a clean clear returns about +264 against only -10 for a
    death; returns that large make the value targets hard to fit. Scaling every reward by the same
    factor keeps the incentives identical but brings returns to a range PPO handles well. Only
    training sees the scaled values; evaluation uses the real REWARDS, so numbers stay comparable
    with run_baselines.py."""
    return {k: v * scale for k, v in REWARDS.items()}


def make_vec_env(stage, n_envs, seed, reward_scale, max_frames=None):
    overrides = {"rewards": scaled_rewards(reward_scale)}
    if max_frames is not None:
        overrides["max_frames"] = max_frames
    # Each env gets its own seed (first reset), so the envs do not play identical games.
    return DummyVecEnv([lambda i=i: curriculum.make_env(stage, seed=seed + i, **overrides)
                        for i in range(n_envs)])


class ModelAgent:
    """Wraps a model as a baselines-style agent: act(obs, mask, rng) -> int, deterministic."""
    def __init__(self, model):
        self.model = model

    def __call__(self, obs, mask, rng):
        action, _ = self.model.predict(obs, action_masks=mask, deterministic=True)
        return int(action)


def eval_model(model, stage, episodes, max_frames=None):
    overrides = {} if max_frames is None else {"max_frames": max_frames}
    return evaluate(stage, ModelAgent(model), episodes, seed0=EVAL_SEED0, **overrides)["summary"]


class EvalCallback(BaseCallback):
    """Every `every` timesteps: evaluate, print one line, append to curve.csv, keep best.zip."""
    def __init__(self, out, stage, every, episodes, max_frames):
        super().__init__()
        self.out, self.stage, self.every = out, stage, every
        self.episodes, self.max_frames = episodes, max_frames
        self.next_eval = every
        self.best = -np.inf
        self.start = time.time()

    def _on_training_start(self):
        with open(os.path.join(self.out, "curve.csv"), "w", newline="") as f:
            csv.writer(f).writerow(CURVE_FIELDS)

    def _on_step(self):
        if self.num_timesteps >= self.next_eval:
            self.next_eval += self.every
            self.run_eval()
        return True

    def run_eval(self):
        s = eval_model(self.model, self.stage, self.episodes, self.max_frames)
        row = [self.num_timesteps, s["mean_return"], s["win_rate"],
               s["mean_pellet_fraction"], s["mean_frames"]]
        with open(os.path.join(self.out, "curve.csv"), "a", newline="") as f:
            csv.writer(f).writerow(row)
        print(f"t={row[0]} return={row[1]:.1f} win={row[2]:.2f} pellets={row[3]:.2f} "
              f"frames={row[4]:.0f} ({time.time() - self.start:.0f}s)", flush=True)
        if s["mean_return"] > self.best:
            self.best = s["mean_return"]
            self.model.save(os.path.join(self.out, "best.zip"))


def train(args):
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    env = make_vec_env(args.stage, args.n_envs, args.seed, args.reward_scale, args.max_frames)
    if args.resume:
        # sb3's load uses torch.load(weights_only=True) for the network weights.
        model = MaskablePPO.load(args.resume, env=env)
    else:
        model = MaskablePPO(
            "MlpPolicy", env, seed=args.seed, verbose=0,
            n_steps=args.n_steps, batch_size=args.batch_size, n_epochs=args.n_epochs,
            # gamma is per DECISION step (~13 frames each): 0.99 looks ~100 steps = ~1300 frames ahead.
            gamma=args.gamma, gae_lambda=args.gae_lambda,
            learning_rate=args.learning_rate, ent_coef=args.ent_coef,
            policy_kwargs={"net_arch": list(args.net_arch)})
    cb = EvalCallback(args.out, args.stage, args.eval_every, args.eval_episodes, args.max_frames)
    model.learn(total_timesteps=args.timesteps, callback=cb, reset_num_timesteps=not args.resume)
    model.save(os.path.join(args.out, "model.zip"))
    return model


def load_and_eval(args):
    # SECURITY: sb3's load_from_zip_file reads network weights with torch.load(weights_only=True)
    # (checked in stable-baselines3 2.9.2), so a tampered .zip cannot run arbitrary pickle code
    # through the weights. Still only load files you made yourself.
    model = MaskablePPO.load(args.load_and_eval, device="cpu")
    s = eval_model(model, args.stage, args.episodes, args.max_frames)
    print(f"{args.load_and_eval} on {args.stage} ({args.episodes} episodes, seeds {EVAL_SEED0}+)")
    for k, v in s.items():
        print(f"  {k:22s} {v:10.3f}")
    return s


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", required=True, choices=list(curriculum.STAGES))
    p.add_argument("--timesteps", type=int, default=300_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--eval-every", type=int, default=20_000)
    p.add_argument("--eval-episodes", type=int, default=50)
    p.add_argument("--max-frames", type=int, default=None, help="override the stage's max_frames")
    p.add_argument("--resume", default=None, help="model .zip to continue training from")
    p.add_argument("--reward-scale", type=float, default=0.1)
    p.add_argument("--n-steps", type=int, default=512, help="per env")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--n-epochs", type=int, default=10)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--net-arch", type=int, nargs="+", default=[64, 64])
    p.add_argument("--load-and-eval", default=None, metavar="PATH", help="evaluate a saved model and exit")
    p.add_argument("--episodes", type=int, default=50, help="episodes for --load-and-eval")
    args = p.parse_args(argv)
    if not args.load_and_eval and not args.out:
        p.error("--out is required when training")
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.load_and_eval:
        load_and_eval(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
