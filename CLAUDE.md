# pacmanRL: project context

Read by the main chat and by every subagent (researcher, developer, code-reviewer).
It holds facts about THIS project. The generic agents live in `~/.claude/agents/`.

## Workflow
This project uses the orchestrator workflow with researcher / developer / code-reviewer
subagents, in **lean mode** (review only logic changes, short reports, few rounds). The process
is defined once, for all projects, here:

@~/.claude/orchestration.md

## What this is
A Pac-Man game in pygame, being rebuilt step by step as the base for reinforcement
learning. An earlier RL attempt failed; its code is on the `legacy-dqn` branch (known causes:
broken state features, reward timing, a never-updated target network, exploration that collapsed
within ~1,400 steps, agent/game interface drift). `main` (on GitHub) holds the rebuilt game plus
the work below; feature work branches from it. `game-only` is an older milestone (the game with
no RL code), now an ancestor of `main`.

**Current goal: the RL environment plan in `docs/rl-plan.md`** (approved; stage statuses are
tracked there). Read it before starting RL-related work.

**The owner is learning from this work.** Prefer small commits, WHY-comments, and commit
messages that teach. Clear beats clever.

## Layout (`pacman-v3/`)
- `pacmanGame.py`: thin pygame front-end (window, drawing, events, clock). **It starts its
  loop on import**, so it is only tested via `test_game_play.py`.
- `game.py`: `Game` owns all logic state; `tick(presses)` runs one frame. No pygame.
- `ghosts.py`: ghost data + AI (no pygame). `player.py`: Pac-Man's state.
- `tiles.py`: pure tile/pixel helpers (true tile, next decision tile, can_turn).
- `movement.py`: pure turning rules: `press` (persistent turn queue, late-turn forgiveness),
  `step`, `CORNER_TOLERANCE`.
- `debug_overlay.py`: drawing-only debug views. F3 toggles debug mode; while on, `1` player
  data, `2` ghost data, `3` hitbox dots. The dots mark a 26x24 box at each ghost's top-left,
  which does NOT match the real collision area (ghost centre vs Pac-Man centre, |diff| <= 15).
- `drills.py`: corridor drills (pure): the owner's 23 corridors, train/held-out split, spawn picker.
- `cnn_policy.py`: `GridCNN` features extractor for `train.py --obs grid` (tested in `test_train.py`).
- `board.py`: the maze, `board[row][col]`. Codes: 0 empty, 1/2 horizontal/vertical wall,
  3-6 curves, 7 pellet, 8 power pellet, 9 ghost gate, `'-'` void. (`noPellets` is unused.)
- `assets/`: sprites. `requirements.txt`: `pygame` only.
- `docs/rl-plan.md`: the RL environment plan.

## Run and test (always from the repo root: asset paths are relative to it)
```
python pacman-v3/pacmanGame.py          # play
python pacman-v3/test_tiles.py          # unit tests, plain unittest, nothing to install
python pacman-v3/test_movement.py
python pacman-v3/test_debug_overlay.py
python pacman-v3/test_ghosts.py         # also test_player.py, test_game.py (Game.tick, no pygame)
python pacman-v3/test_golden_trace.py   # seeded full-game runs vs golden/traces.json (~2 s)
python pacman-v3/test_action_mask.py   # legal-action mask for the RL env
python pacman-v3/test_env_api.py       # Gymnasium check_env, seeding, random-agent smoke test
python pacman-v3/test_curriculum.py     # stage presets (curriculum.py): obs/env under every GameConfig
python pacman-v3/test_grid_obs.py       # grid observation (grid_obs.py): maze planes, PacmanEnv(obs_mode='grid')
python pacman-v3/test_game_play.py      # plays the REAL game headless with scripted keys (~30 s)
python pacman-v3/test_baselines.py      # baseline agents + evaluate (stage 7a)
python pacman-v3/test_drills.py         # corridor drills + varied one-ghost starts
python pacman-v3/run_drills.py          # [--episodes N] death rate per drill corridor (~40 s)
python pacman-v3/run_baselines.py       # [--episodes N] table of 3 baseline agents x 5 stages (no variants/drills)
python pacman-v3/test_train.py          # MaskablePPO smoke test (train.py, stage 7b)
python pacman-v3/train.py --stage reach_target --out runs/x   # train; --load-and-eval PATH to evaluate
#   mixed training: --mix-stage STAGE [--mix-envs K] (K of --n-envs run it; default half; --max-frames
#   applies to --stage and the main eval only). --extra-eval STAGE (repeatable) -> extra_curve.csv
python pacman-v3/test_watch.py          # viewer + render.py, headless
python pacman-v3/watch.py --stage reach_target --model runs/x/best.zip   # watch an agent play (--agent random_legal|greedy_pellet|greedy_flee; SPACE pause, UP/DOWN speed, R restart, ESC quit)
```
`test_game_play.py` fakes the clock and event queue, records per-frame snapshots (player and
ghosts), and reloads `board` each run (the game mutates its maze). Any new behaviour in
`pacmanGame.py` should get a scenario there. About 100 tests in total.

## Domain facts reviewers and developers need
- Tiles are 26x24 px (28 cols x 31 rows); Pac-Man moves 2 px/frame at 60 fps, so he lands on
  a tile centre every 13 frames sideways and 12 vertically.
- Direction codes: 0 right, 1 left, 2 up, 3 down.
- Position is the sprite's top-left pixel. Pac-Man's centre is `(x+13, y+12)`; a ghost's centre
  is `(x+12, y+11)`. Pac-Man starts at (364, 552), centred in a tile.
- Collision with ghosts is the per-frame pixel overlap check; keep it per-frame.
- Ghosts are separate pixel-based logic with their own speeds (3 dead, 2 normal, 1 while
  frightened). Eaten ghosts return to the cage, revive (box=True: dangerous again even during
  power, as in the original) and resume. Leave ghost code alone unless the change is about ghosts.
- The side tunnel is unreachable on this board (edge tiles are void).

## Conventions
- Python, `unittest`, no new dependencies without the owner's OK.
- Pure functions for logic (testable); the game script stays thin.
- Commit message: subject, then WHY, WHAT, HOW IT WAS VALIDATED. Attribution trailer:
  `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>`
- Stage explicit paths. **Do not stage** the untracked duplicate `pacmanRL/` folder inside the
  repo.
- Commit locally only; the owner approves any push or merge. `main` on GitHub moves by
  fast-forward when the owner says so (it was moved to `rl-env` on 2026-11-24).

## Security and safety (specific to this project)
- Never commit model weights (`*.pth`), caches or generated files. `.gitignore` covers them.
- When RL code returns: load weights with `torch.load(..., weights_only=True)`.
- SB3 model zips: weights load with `weights_only=True`, but the zip's cloudpickled `data` entry can run code, so only load zips you trained yourself.
- `test_game_play.py` `exec`s the repo's own `pacmanGame.py` only; never point it at other files.

## Good research topics
Original Pac-Man ghost behaviour (targeting, scatter/chase), headless game testing,
Gymnasium environment API (`reset`/`step`, terminated vs truncated), action masking, masked PPO
(sb3-contrib), reward design, curriculum learning.

## Skills
None assigned yet.
