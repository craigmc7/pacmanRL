# pacmanRL

A Pac-Man game in pygame, rebuilt step by step, and a reinforcement learning (RL) project on top of it. An agent learns to play with masked PPO, starting on easy versions of the game and moving to harder ones.

This is a learning project. Commit messages explain what changed and why, and the docs record each training run, including the ones that failed.

## Branches

| branch | what it holds | use it to |
|---|---|---|
| `main` | the rebuilt game, the RL environment, training and docs | read or run the project |
| `rl-env` | the same, plus any newer work not yet moved to `main` | see the latest |
| `game-only` | the rebuilt game before any RL code | learn how the game works |
| `legacy-dqn` | the first RL attempt (DQN and PPO), which failed | compare old and new |
| `master` | the initial commit, a one-line README | nothing; kept for history |

Work happens on `rl-env`. `main` moves forward to match it when the owner approves.

## Where the project stands

See [docs/research-log.md](docs/research-log.md) for numbers.

- **Reach one pellet:** solved.
- **Clear the maze, no ghosts:** solved with sampled actions after adding varied starting positions (entry 6).
- **Avoid one ghost:** not solved. Corridor drills taught the agent to dodge in the corridors it trained on, but the skill did not carry to new corridors, and it lost the full maze clear (entry 9).
- **Eat ghosts, four ghosts:** not started.

## Setup

Python 3.11. Run every command from the repo root, because asset paths are relative to it.

    pip install -r pacman-v3/requirements.txt

## Play the game

    python pacman-v3/pacmanGame.py

Arrow keys move Pac-Man. You have 3 lives. F3 toggles a debug overlay (off by default). While it is on, the number keys switch views and never affect the game:

- `1` player: true tile, next decision tile, x, y, direction and queued turn
- `2` ghosts: name, tile, x, y and direction beside each ghost
- `3` hitboxes: four red dots at the corners of each ghost's 26x24 box

## Train, evaluate and watch an agent

    python pacman-v3/train.py --stage reach_target --timesteps 300000 --seed 0 --out runs/reach_target_s0
    python pacman-v3/train.py --load-and-eval runs/reach_target_s0/best.zip --stage reach_target --episodes 50
    python pacman-v3/watch.py --stage reach_target --model runs/reach_target_s0/best.zip

Add `--obs grid` to train on the maze as image planes in place of the 60-number summary. In the viewer, SPACE pauses, UP and DOWN change speed, R restarts and ESC quits.

Trained models and run folders are not in the repo. Load only model files you trained yourself: a model zip can run code when loaded.

Scripted agents give a bar to compare against:

    python pacman-v3/run_baselines.py
    python pacman-v3/run_drills.py

### Stages

Defined in `pacman-v3/curriculum.py`.

| stage | what the agent faces |
|---|---|
| `reach_target` | one pellet, no ghosts |
| `clear_pellets` | the full maze, no ghosts |
| `clear_pellets_varied`, `_random_start`, `_thinned` | training variants: random start, fewer pellets, or both |
| `one_ghost_no_power` (and `_varied`) | one ghost, 3 lives, power pellets off |
| `corridor_drill` (and `_test`) | a short head-on meeting in one corridor; `_test` uses corridors held out from training |
| `one_ghost` | one ghost with power pellets |
| `full_game` | four ghosts |

## How the code is organized

Everything is in `pacman-v3/`. The game logic has no pygame in it, so tests and training run without a window.

| layer | files |
|---|---|
| Game logic | `game.py` (one frame of the game), `player.py`, `ghosts.py` (ghost AI), `movement.py` (turning rules), `tiles.py`, `board.py` (the maze), `config.py` (switches for easier versions) |
| Screen | `pacmanGame.py` (the playable game), `render.py`, `watch.py`, `debug_overlay.py` |
| RL environment | `pacman_env.py` (Gymnasium environment and rewards), `action_mask.py`, `features.py` (60-number observation), `grid_obs.py` (grid observation) |
| Training | `train.py`, `cnn_policy.py`, `curriculum.py`, `drills.py` |
| Measurement | `baselines.py`, `run_baselines.py`, `run_drills.py`, `bench_throughput.py` |
| Tests | `test_*.py`, with recorded game traces in `golden/` |
| Art | `assets/` |

The agent chooses a direction when Pac-Man is centred in a tile, not on each frame. Moves into walls are masked out.

## Docs

| file | what it holds |
|---|---|
| [docs/rl-plan.md](docs/rl-plan.md) | the staged plan for the RL environment |
| [docs/research-log.md](docs/research-log.md) | one entry per training effort, with results and comparisons |
| [docs/decisions.md](docs/decisions.md) | choices the owner made, and why |
| [docs/agent-workflow.md](docs/agent-workflow.md) | how the AI agents that help build this work together |
| [CLAUDE.md](CLAUDE.md) | project context for those agents |

## How turning works for a human player

Pac-Man moves in pixels (2 px per frame), but turns happen on the tile grid. Tiles are 26x24 px, so he lands on a tile centre every 13 frames sideways and every 12 vertically.

- Pressing the way he is going clears any queued turn.
- Pressing the opposite way reverses him at once.
- Pressing a left or right turn queues it. The newest press wins. He takes it at the first junction where it is open, with no timeout.
- A turn pressed up to 6 px after a junction still counts (`CORNER_TOLERANCE` in `movement.py`).

## Tests

Plain `unittest`. Run one file, or all of them in PowerShell:

    python pacman-v3/test_game.py
    Get-ChildItem pacman-v3/test_*.py | ForEach-Object { python $_.FullName }
