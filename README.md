# pacmanRL: legacy-dqn branch

The first reinforcement learning attempt on this Pac-Man game, kept for reference. It did not work, and it is no longer developed. The rebuilt game and the current RL work are on [`main`](https://github.com/craigmc7/pacmanRL/tree/main).

## What was tried

| setup | script | algorithm | game it trains on |
|---|---|---|---|
| A | `pacman-v3/agent.py` | DQN-style, one network | `pacmanv6.py`: four ghosts |
| B | `pacman-v3/DQNagent.py` | DQN with replay and a target network | `pacmanNoGhostsTileMovement.py`: no ghosts |
| C | `pacman-v3/DQNfromStableBaselines` | Stable-Baselines3 PPO | same as B |

No scores were recorded.

## Why it failed

Found by reading the code later:

- Setup B builds a target network and never updates it.
- Setup B marks a timeout the same way as a success.
- Setup B reads the maze with row and column swapped in places.
- Exploration in setup A has no floor, because of a typo (`espilon`).
- The environment and the agents drifted out of step with each other.

The full write-up is entry 1 of [the research log](https://github.com/craigmc7/pacmanRL/blob/main/docs/research-log.md).

## Files

All in `pacman-v3/`.

| files | what they are |
|---|---|
| `pacmanGame.py`, `board.py`, `assets/` | the original playable game, maze and sprites |
| `pacmanv6.py`, `pacmanNoGhosts.py`, `pacmanNoGhostsTileMovement.py` | game variants wrapped for training |
| `pacmanENV.py` | an unfinished Gym wrapper |
| `agent.py`, `model.py` | setup A and its network |
| `DQNagent.py`, `QNet.py` | setup B and its network |
| `trainedAI.py`, `modelview.py` | load saved weights |
| `floodfill.py`, `helper.py` | pathfinding and plotting helpers |
| `model/` | saved weights, with no record of how well they did |

## Running it

Treat the code as a record. Parts of it do not run as written. If you load a `.pth` file, pass `weights_only=True` to `torch.load`.
