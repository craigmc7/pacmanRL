"""Watch an agent play the RL environment in a pygame window, frame by frame, at real speed.

    python pacman-v3/watch.py --stage reach_target --model runs/reach_target_s0/best.zip
    python pacman-v3/watch.py --stage full_game --agent greedy_flee --episodes 2 --fps 120

Keys: SPACE pause/resume, UP/DOWN faster/slower (fps x2 or /2, 5..960), R restart the episode,
ESC or closing the window quits.

HOW the animation works: PacmanEnv.step() runs up to 13 game ticks internally. We set
env.frame_callback so it is called after EVERY tick; there we handle keys, draw the frame and
sleep with pygame's Clock to hold the chosen fps. The env itself never knows about pygame.
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pygame  # noqa: E402

import curriculum  # noqa: E402
import render  # noqa: E402
from baselines import AGENTS  # noqa: E402

REPO_ROOT = os.path.dirname(HERE)   # asset paths ("pacman-v3/assets/...") are relative to this
MIN_FPS, MAX_FPS = 5, 960


class _Quit(Exception):
    pass


class _Restart(Exception):
    pass


def resolve_obs(obs, model_path):
    """'auto' -> obs recorded in config.json beside the model, else 'vector'."""
    if obs != "auto":
        return obs
    if model_path and os.path.isfile(model_path):
        import train
        return train.read_config(model_path).get("obs", "vector")
    return "vector"


def load_model_agent(path):
    """Model file -> the same act wrapper train.py uses for evaluation. Only load files you made."""
    if not os.path.isfile(path):
        raise SystemExit(f"error: model file not found: {path}")
    from sb3_contrib import MaskablePPO   # lazy: baseline agents need no sb3
    import train
    return train.ModelAgent(MaskablePPO.load(path, device="cpu"))   # weights_only-safe load


class Viewer:
    def __init__(self, stage, agent_name, fps, scale, max_seconds=None, result_seconds=1.5):
        pygame.init()
        self.stage, self.agent_name = stage, agent_name
        self.fps, self.paused = fps, False
        self.result_seconds = result_seconds
        self.deadline = None if max_seconds is None else time.time() + max_seconds
        self.size = (render.WIDTH, render.HEIGHT + render.HUD_HEIGHT)
        self.window_size = (int(self.size[0] * scale), int(self.size[1] * scale))
        self.window = pygame.display.set_mode(self.window_size)
        pygame.display.set_caption(f"pacmanRL watch: {stage} / {agent_name}")
        self.canvas = pygame.Surface(self.size)
        self.assets = render.Assets()
        self.clock = pygame.time.Clock()
        self.env = None
        self.episode = 0
        self.ticks = 0          # frame_callback calls this episode
        self.steps = 0
        self.last_reward, self.last_events = 0.0, []
        self.banner = None

    def pump(self):
        """Handle the event queue; raises _Quit / _Restart."""
        if self.deadline is not None and time.time() > self.deadline:
            raise _Quit
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                raise _Quit
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    raise _Quit
                if event.key == pygame.K_SPACE:
                    self.paused = not self.paused
                elif event.key == pygame.K_UP:
                    self.fps = min(MAX_FPS, self.fps * 2)
                elif event.key == pygame.K_DOWN:
                    self.fps = max(MIN_FPS, self.fps / 2)
                elif event.key == pygame.K_r:
                    raise _Restart

    def hud_lines(self):
        g = self.env.game
        events = ", ".join(self.last_events) or "-"
        return [
            f"{self.stage} | {self.agent_name} | episode {self.episode + 1} | fps {self.fps:g}"
            + ("  PAUSED" if self.paused else ""),
            f"score {g.score}  lives {g.lives}  pellets left {g.pellets_left}  "
            f"step {self.steps}  frames {self.ticks}",
            f"last reward {self.last_reward:+.1f}  events: {events}",
        ]

    def present(self):
        render.draw_game(self.canvas, self.assets, self.env.game, self.ticks)
        render.draw_hud(self.canvas, self.assets, self.hud_lines())
        if self.banner:
            render.draw_banner(self.canvas, self.assets, self.banner)
        if self.window_size == self.size:
            self.window.blit(self.canvas, (0, 0))
        else:
            pygame.transform.smoothscale(self.canvas, self.window_size, self.window)
        pygame.display.flip()

    def on_frame(self):
        """env.frame_callback: runs after every game tick."""
        self.ticks += 1
        self.pump()
        self.present()
        while self.paused:
            self.clock.tick(30)
            self.pump()
            self.present()
        self.clock.tick(self.fps)

    def show_result(self, text):
        end = time.time() + self.result_seconds
        self.banner = text
        while time.time() < end:
            self.pump()
            self.present()
            self.clock.tick(30)
        self.banner = None

    def play_episode(self, agent, seed):
        env = self.env
        rng = np.random.default_rng(seed)
        obs, info = env.reset(seed=seed)
        self.ticks = self.steps = 0
        self.last_reward, self.last_events = 0.0, []
        total, events = 0.0, []
        terminated = truncated = False
        self.present()
        while not (terminated or truncated):
            obs, r, terminated, truncated, info = env.step(agent(obs, env.action_masks(), rng))
            total += r
            self.steps += 1
            self.last_reward, self.last_events = r, info["events"]
            events += info["events"]
        outcome = "WIN" if "won" in events else "GAME OVER" if "game_over" in events else "TIME LIMIT"
        return {"outcome": outcome, "return": total, "frames": info["frames"],
                "steps": self.steps, "callbacks": self.ticks}


def watch(stage, agent, agent_name, episodes=3, fps=60, seed=0, scale=1.0, max_seconds=None,
          result_seconds=1.5, obs_mode="vector"):
    """Play `episodes` episodes in a window; returns the list of per-episode result dicts."""
    viewer = Viewer(stage, agent_name, fps, scale, max_seconds, result_seconds)
    viewer.env = env = curriculum.make_env(stage, obs_mode=obs_mode)
    env.frame_callback = viewer.on_frame
    results = []
    try:
        i = 0
        while i < episodes:
            viewer.episode = i
            try:
                res = viewer.play_episode(agent, seed + i)
                results.append(res)
                print(f"episode {i + 1}: {res['outcome']} return={res['return']:.1f} frames={res['frames']}",
                      flush=True)
                viewer.show_result(f"{res['outcome']}   return {res['return']:.1f}")
                i += 1
            except _Restart:
                viewer.banner = None   # same seed again
    except _Quit:
        pass
    finally:
        pygame.quit()
    if results:
        n = len(results)
        print(f"summary: {n} episodes, {sum(r['outcome'] == 'WIN' for r in results)} wins, "
              f"mean return {np.mean([r['return'] for r in results]):.1f}, "
              f"mean frames {np.mean([r['frames'] for r in results]):.0f}")
    return results


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", required=True, choices=list(curriculum.STAGES))
    p.add_argument("--model", default=None, help="MaskablePPO .zip (needed for --agent model)")
    p.add_argument("--obs", default="auto", choices=["vector", "grid", "auto"],
                   help="observation for a model agent; auto = config.json beside the model, else "
                        "vector. Baseline agents always get the vector env (--obs is ignored).")
    p.add_argument("--agent", default="model", choices=["model", *AGENTS])
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--fps", type=float, default=60)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--max-seconds", type=float, default=None, help="quit after this long (tests/demos)")
    p.add_argument("--result-seconds", type=float, default=1.5, help="how long to show each result")
    args = p.parse_args(argv)
    if args.agent == "model" and not args.model:
        p.error("--model is required with --agent model")
    return args


def main(argv=None):
    args = parse_args(argv)
    model_path = os.path.abspath(args.model) if args.model else None   # before chdir
    agent = load_model_agent(model_path) if args.agent == "model" else AGENTS[args.agent]
    obs = resolve_obs(args.obs, model_path) if args.agent == "model" else "vector"
    os.chdir(REPO_ROOT)    # so the relative asset paths work from any directory
    watch(args.stage, agent, args.agent, args.episodes, args.fps, args.seed, args.scale,
          args.max_seconds, args.result_seconds, obs)


if __name__ == "__main__":
    main()
