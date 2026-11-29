"""Train a MaskablePPO agent on one curriculum stage (stage 7b of docs/rl-plan.md).

    python pacman-v3/train.py --stage reach_target --timesteps 300000 --seed 0 --out runs/reach_target_s0
    python pacman-v3/train.py --load-and-eval runs/reach_target_s0/best.zip --stage reach_target --episodes 50

WHY MaskablePPO: the env publishes a legal-action mask (env.action_masks()); the masked policy
never samples a wall, so it does not waste steps learning what the mask already knows.
MaskablePPO finds `action_masks` on each env through the vec env by itself (no ActionMasker).

--obs grid trains on the (10,31,28) maze planes with a small CNN (cnn_policy.py) instead of the
60-float vector; --load-and-eval reads config.json beside the model for obs and stage.

--mix-stage STAGE [--mix-envs K] trains on two stages at once: K of the --n-envs environments
run the mix stage, the rest --stage. --extra-eval STAGE (repeatable) also evaluates that stage at
every eval point.

Output dir: config.json (all args), curve.csv (periodic evaluation), extra_curve.csv (with
--extra-eval), model.zip (final), best.zip (best sampled eval return on the eval stage).
runs/ and *.zip are git-ignored.
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import curriculum  # noqa: E402
from baselines import evaluate  # noqa: E402
from cnn_policy import GridCNN  # noqa: E402
from pacman_env import REWARDS  # noqa: E402

from sb3_contrib import MaskablePPO  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv  # noqa: E402

EVAL_SEED0 = 1000   # evaluation seeds 1000+, training seeds are --seed + env index (small numbers)
# The first five columns are the DETERMINISTIC evaluation (as in older curves); the rest are
# the sampled evaluation and the stall measure (see EvalCallback.run_eval).
CURVE_FIELDS = ["timesteps", "mean_return", "win_rate", "pellet_fraction", "mean_frames",
                "sampled_mean_return", "sampled_win_rate", "sampled_pellet_fraction",
                "sampled_mean_frames", "stall_frac_det", "stall_frac_sampled",
                "game_over_det", "game_over_sampled"]
SAMPLE_SEED = 12345   # fixed torch seed for sampled evaluation: same weights -> same numbers
# extra_curve.csv: one row per (eval point, --extra-eval stage), both evaluation modes.
EXTRA_METRICS = ("mean_return", "win_rate", "game_over_rate", "mean_pellet_fraction",
                 "mean_frames", "stall_frac")
EXTRA_FIELDS = ["timesteps", "stage"] + [
    f"{k.replace('mean_pellet', 'pellet')}_{mode}" for mode in ("det", "sampled") for k in EXTRA_METRICS]


def scaled_rewards(scale, overrides=None):
    """REWARDS * scale, same keys. WHY: a clean clear returns about +264 against only -10 for a
    death; returns that large make the value targets hard to fit. Scaling every reward by the same
    factor keeps the incentives identical but brings returns to a range PPO handles well. Only
    training sees the scaled values; evaluation uses the real REWARDS, so numbers stay comparable
    with run_baselines.py. `overrides` ({key: real unscaled value}) replaces REWARDS entries BEFORE
    scaling, e.g. {'life_lost': -50} with scale 0.1 trains at -5 (training-only experiments)."""
    return {k: v * scale for k, v in {**REWARDS, **(overrides or {})}.items()}


def make_vec_env(stage, n_envs, seed, reward_scale, max_frames=None, obs="vector",
                 reward_overrides=None, mix_stage=None, mix_envs=0):
    """n_envs training envs. With mix_stage, the LAST mix_envs of them run it instead of stage.
    WHY split by env: PPO collects the same number of steps from every env, so the env share is
    exactly the share of training steps, however short one stage's episodes are."""
    overrides = {"rewards": scaled_rewards(reward_scale, reward_overrides), "obs_mode": obs}
    main = dict(overrides)
    if max_frames is not None:
        # Only for `stage`: a mix stage keeps its preset (a global 7200 would ruin a 300-frame drill).
        main["max_frames"] = max_frames
    first_mix = n_envs - (mix_envs if mix_stage else 0)
    specs = [(stage, main) if i < first_mix else (mix_stage, overrides) for i in range(n_envs)]
    # Each env gets its own seed (first reset), so the envs do not play identical games.
    return DummyVecEnv([lambda i=i, s=s, kw=kw: curriculum.make_env(s, seed=seed + i, **kw)
                        for i, (s, kw) in enumerate(specs)])


class ModelAgent:
    """Wraps a model as a baselines-style agent: act(obs, mask, rng) -> int. deterministic=True
    takes the argmax action; False samples from the policy, as PPO does while training."""
    def __init__(self, model, deterministic=True):
        self.model = model
        self.deterministic = deterministic

    def __call__(self, obs, mask, rng):
        action, _ = self.model.predict(obs, action_masks=mask, deterministic=self.deterministic)
        return int(action)


def eval_model(model, stage, episodes, max_frames=None, obs="vector", deterministic=True):
    overrides = {"obs_mode": obs}
    if max_frames is not None:
        overrides["max_frames"] = max_frames
    agent = ModelAgent(model, deterministic)
    if deterministic:
        return evaluate(stage, agent, episodes, seed0=EVAL_SEED0, **overrides)["summary"]
    # Sampling draws from torch's global RNG. Seed it so the same weights always score the same,
    # but put the training run's RNG state back afterwards so evaluating does not change training.
    # (Not model.set_random_seed: that reseeds python/numpy/torch globally in the middle of training.)
    saved = torch.get_rng_state()
    torch.manual_seed(SAMPLE_SEED)
    try:
        return evaluate(stage, agent, episodes, seed0=EVAL_SEED0, **overrides)["summary"]
    finally:
        torch.set_rng_state(saved)


class EvalCallback(BaseCallback):
    """Every `every` timesteps: evaluate, print one line, append to curve.csv, keep best.zip."""
    def __init__(self, out, stage, every, episodes, max_frames, obs="vector", extra_stages=()):
        super().__init__()
        self.obs = obs
        self.extra_stages = list(extra_stages)
        self.out, self.stage, self.every = out, stage, every
        self.episodes, self.max_frames = episodes, max_frames
        self.next_eval = every
        self.best = -np.inf
        self.start = time.time()

    def _on_training_start(self):
        path = os.path.join(self.out, "curve.csv")
        self.ncols = len(CURVE_FIELDS)
        if not os.path.exists(path):      # header only for a new file
            with open(path, "w", newline="") as f:
                csv.writer(f).writerow(CURVE_FIELDS)
        else:
            # --resume into an older curve.csv: keep its header as is and write only the columns
            # it has, so the file stays rectangular and readable (new columns are not added).
            with open(path, newline="") as f:
                header = next(csv.reader(f), [])
            if header == CURVE_FIELDS[:len(header)]:
                self.ncols = len(header)
        extra = os.path.join(self.out, "extra_curve.csv")
        if self.extra_stages and not os.path.exists(extra):
            with open(extra, "w", newline="") as f:
                csv.writer(f).writerow(EXTRA_FIELDS)

    def _on_step(self):
        if self.num_timesteps >= self.next_eval:
            self.next_eval += self.every
            self.run_eval()
        return True

    def run_eval(self):
        # Both modes, same episodes. WHY: on ghostless stages nothing is random, so the
        # deterministic eval is ONE trajectory (n=1) and the argmax policy can flip between
        # "plays well" and an A-B-A-B bounce after a tiny weight change. Sampling, as PPO
        # trains, shows what the policy actually does.
        s = eval_model(self.model, self.stage, self.episodes, self.max_frames, self.obs)
        q = eval_model(self.model, self.stage, self.episodes, self.max_frames, self.obs,
                       deterministic=False)
        row = [self.num_timesteps, s["mean_return"], s["win_rate"],
               s["mean_pellet_fraction"], s["mean_frames"],
               q["mean_return"], q["win_rate"], q["mean_pellet_fraction"], q["mean_frames"],
               s["stall_frac"], q["stall_frac"],
               s["game_over_rate"], q["game_over_rate"]]
        with open(os.path.join(self.out, "curve.csv"), "a", newline="") as f:
            csv.writer(f).writerow(row[:self.ncols])
        print(f"t={row[0]} det[ret={row[1]:.1f} win={row[2]:.2f} pel={row[3]:.2f} fr={row[4]:.0f} "
              f"stall={row[9]:.2f}] samp[ret={row[5]:.1f} win={row[6]:.2f} pel={row[7]:.2f} "
              f"fr={row[8]:.0f} stall={row[10]:.2f}] ({time.time() - self.start:.0f}s)", flush=True)
        # best.zip is chosen on the SAMPLED return: the deterministic score can be one lucky or
        # unlucky trajectory on ghostless stages (see above).
        if q["mean_return"] > self.best:
            self.best = q["mean_return"]
            self.model.save(os.path.join(self.out, "best.zip"))
        self.run_extra_evals()

    def run_extra_evals(self):
        """Measurement only: never touches best.zip, and leaves torch's RNG (which training
        samples from) as it found it. Each stage uses its own preset max_frames, NOT --max-frames."""
        for stage in self.extra_stages:
            saved = torch.get_rng_state()
            try:
                results = [eval_model(self.model, stage, self.episodes, obs=self.obs, deterministic=d)
                           for d in (True, False)]
            finally:
                torch.set_rng_state(saved)
            row = [self.num_timesteps, stage] + [r[k] for r in results for k in EXTRA_METRICS]
            with open(os.path.join(self.out, "extra_curve.csv"), "a", newline="") as f:
                csv.writer(f).writerow(row)
            s, q = results
            print(f"  extra {stage}: det[ret={s['mean_return']:.1f} win={s['win_rate']:.2f}] "
                  f"samp[ret={q['mean_return']:.1f} win={q['win_rate']:.2f}]", flush=True)


# Hyperparameters that --resume may override (flag given -> replaces the saved value). WHY a
# sentinel default of None: argparse cannot tell "user typed the default" from "not typed".
HYPERPARAMS = {"n_steps": 512, "batch_size": 256, "n_epochs": 10, "gamma": 0.99,
               "gae_lambda": 0.95, "learning_rate": 3e-4, "ent_coef": 0.01}


def load_for_resume(args, env):
    """Load args.resume onto the NEW env. Policy weights, optimizer state and the saved
    hyperparameters come from the file; any hyperparameter flag given explicitly overrides it
    (via sb3's custom_objects). net_arch / obs cannot change: they define the network."""
    # SECURITY: same caveat as load_and_eval: network weights load with torch.load(weights_only=True)
    # but the zip's cloudpickled 'data' entry can run code, so only resume zips you trained yourself.
    overrides = {k: getattr(args, k) for k in HYPERPARAMS if getattr(args, k) is not None}
    try:
        return MaskablePPO.load(args.resume, env=env, device="cpu", custom_objects=overrides)
    except ValueError as e:   # sb3 raises this when the observation/action spaces differ
        raise SystemExit(f"error: cannot resume {args.resume} with --obs {args.obs} on this stage: {e}")


def apply_torch_threads(n):
    """WHY: PyTorch spreads the CNN over all cores by default, so two concurrent runs fight each
    other and both slow down. --torch-threads N caps it. None leaves torch's default alone."""
    if n is not None:
        torch.set_num_threads(n)


def train(args):
    apply_torch_threads(args.torch_threads)
    life = getattr(args, "life_lost_reward", None)
    env = make_vec_env(args.stage, args.n_envs, args.seed, args.reward_scale, args.max_frames, args.obs,
                       None if life is None else {"life_lost": life},
                       mix_stage=args.mix_stage, mix_envs=args.mix_envs)
    if args.resume:
        model = load_for_resume(args, env)
    else:
        if args.obs == "grid":
            # WHY 'CnnPolicy' + our extractor: checked in SB3 2.9.2, a float Box is not recognised
            # as an image (is_image_space wants uint8), so obs reach the extractor untouched
            # (no transpose, no /255). CnnPolicy just lets us plug GridCNN in; the policy/value
            # heads are the default small ones on top of the 256 features (net_arch=[128]).
            policy, policy_kwargs = "CnnPolicy", {
                "features_extractor_class": GridCNN,
                "features_extractor_kwargs": {"features_dim": 256},
                "normalize_images": False, "net_arch": [128]}
        else:
            policy, policy_kwargs = "MlpPolicy", {"net_arch": list(args.net_arch)}
        model = MaskablePPO(
            policy, env, seed=args.seed, verbose=0,
            n_steps=args.n_steps, batch_size=args.batch_size, n_epochs=args.n_epochs,
            # gamma is per DECISION step (~13 frames each): 0.99 looks ~100 steps = ~1300 frames ahead.
            gamma=args.gamma, gae_lambda=args.gae_lambda,
            learning_rate=args.learning_rate, ent_coef=args.ent_coef,
            policy_kwargs=policy_kwargs)
    # Written only after the model loaded/built, so a failed resume leaves no half-made run dir.
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump({**vars(args), "resumed_from": args.resume}, f, indent=2)
    cb = EvalCallback(args.out, args.eval_stage, args.eval_every, args.eval_episodes, args.max_frames,
                      args.obs, args.extra_eval or ())
    # reset_num_timesteps=True even on resume: the counter (and curve.csv) restart at 0, so
    # --timesteps is simply "how many steps this run takes", the same meaning as a fresh run.
    # Policy, value net and optimizer state are kept either way.
    model.learn(total_timesteps=args.timesteps, callback=cb, reset_num_timesteps=True)
    model.save(os.path.join(args.out, "model.zip"))
    return model


def read_config(model_path):
    """config.json next to the model (train.py writes it), or {} if absent."""
    path = os.path.join(os.path.dirname(os.path.abspath(model_path)), "config.json")
    if not os.path.isfile(path):
        return {}
    with open(path) as f:
        return json.load(f)


def load_and_eval(args):
    apply_torch_threads(args.torch_threads)
    cfg = read_config(args.load_and_eval)
    obs = args.obs or cfg.get("obs", "vector")       # explicit --obs wins over config.json
    # Which stage to judge on: an explicit flag, else the one recorded at training time (the eval
    # stage, which may differ from the training stage), else the training stage (old config.json).
    stage = args.stage or args.eval_stage or cfg.get("eval_stage") or cfg.get("stage")
    if not stage:
        raise SystemExit("error: --stage is required (no config.json beside the model)")
    # SECURITY: sb3's load_from_zip_file reads the network WEIGHTS with torch.load(weights_only=True)
    # (checked in stable-baselines3 2.9.2), but the zip also holds a cloudpickled 'data' entry
    # that can run code when loaded. So only load zips you trained yourself.
    model = MaskablePPO.load(args.load_and_eval, device="cpu")
    print(f"{args.load_and_eval} on {stage} [{obs}] ({args.episodes} episodes, seeds {EVAL_SEED0}+)")
    out = {}
    for mode, det in (("deterministic", True), ("sampled", False)):
        out[mode] = s = eval_model(model, stage, args.episodes, args.max_frames, obs, deterministic=det)
        print(f" {mode}:")
        for k, v in s.items():
            print(f"  {k:22s} {v:10.3f}")
    return out


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=list(curriculum.STAGES), help="required unless --load-and-eval finds config.json")
    p.add_argument("--eval-stage", choices=list(curriculum.STAGES), default=None,
                   help="stage for the periodic eval / best.zip (default: --stage). Train on a varied "
                        "stage, judge on the real task. With --load-and-eval: default = config.json's")
    p.add_argument("--obs", choices=["vector", "grid"], default=None,
                   help="observation (training default vector; with --load-and-eval default = config.json)")
    p.add_argument("--timesteps", type=int, default=300_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--eval-every", type=int, default=20_000)
    p.add_argument("--eval-episodes", type=int, default=50)
    p.add_argument("--max-frames", type=int, default=None,
                   help="override max_frames of --stage and the main eval. Not applied to --mix-stage "
                        "or --extra-eval, which keep their presets")
    p.add_argument("--mix-stage", choices=list(curriculum.STAGES), default=None,
                   help="second training stage, run by --mix-envs of the --n-envs environments")
    p.add_argument("--mix-envs", type=int, default=None,
                   help="environments running --mix-stage (default: n-envs // 2; 1 <= K < n-envs)")
    p.add_argument("--extra-eval", action="append", choices=list(curriculum.STAGES), default=None,
                   metavar="STAGE", help="also evaluate STAGE at every eval point (repeatable); "
                                         "rows go to extra_curve.csv, best.zip is unaffected")
    p.add_argument("--resume", default=None,
                   help="model .zip to continue from (e.g. onto another stage). Keeps weights and "
                        "optimizer state; --obs defaults to the model's config.json; --timesteps = "
                        "ADDITIONAL steps, curve.csv counts from 0; hyperparameter flags given "
                        "explicitly override the saved ones (net-arch cannot change)")
    p.add_argument("--reward-scale", type=float, default=0.1)
    p.add_argument("--life-lost-reward", type=float, default=None,
                   help="TRAINING-only life_lost reward in real units (e.g. -50; reward-scale applies "
                        "on top). Evaluation always uses the real REWARDS. Default: unchanged")
    p.add_argument("--n-steps", type=int, default=None, help="per env")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--n-epochs", type=int, default=None)
    p.add_argument("--gamma", type=float, default=None)
    p.add_argument("--gae-lambda", type=float, default=None)
    p.add_argument("--learning-rate", type=float, default=None)
    p.add_argument("--ent-coef", type=float, default=None)
    p.add_argument("--net-arch", type=int, nargs="+", default=[64, 64])
    p.add_argument("--torch-threads", type=int, default=None, help="cap torch's CPU threads (default: torch's own)")
    p.add_argument("--load-and-eval", default=None, metavar="PATH", help="evaluate a saved model and exit")
    p.add_argument("--episodes", type=int, default=50, help="episodes for --load-and-eval")
    args = p.parse_args(argv)
    if not args.load_and_eval:
        if not args.out:
            p.error("--out is required when training")
        if not args.stage:
            p.error("--stage is required when training")
        args.eval_stage = args.eval_stage or args.stage    # resolved here so config.json records it
        if args.mix_stage:
            if args.mix_envs is None:
                args.mix_envs = args.n_envs // 2
            if not 1 <= args.mix_envs < args.n_envs:
                p.error(f"--mix-envs must satisfy 1 <= K < --n-envs ({args.n_envs}), got {args.mix_envs}")
        elif args.mix_envs is not None:
            p.error("--mix-envs needs --mix-stage")
        if args.resume:
            args.obs = args.obs or read_config(args.resume).get("obs", "vector")
        else:
            for k, v in HYPERPARAMS.items():     # fresh run: unset flags take the defaults
                if getattr(args, k) is None:
                    setattr(args, k, v)
            args.obs = args.obs or "vector"
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.load_and_eval:
        load_and_eval(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
