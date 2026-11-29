# Research log

One entry per training effort: what the algorithm was, what happened, how it compares to earlier work. Numbers come from `runs/*/curve.csv`, `--load-and-eval` and `docs/rl-plan.md`. A number marked "n=1" comes from an evaluation that replayed one trajectory (see entry 5).

Entry template for future runs: setup (stage, observation, algorithm, hyperparameters, steps, wall time), results (curve milestones, fresh-episode evaluation, sampled and deterministic), comparison (against baselines and the previous entries, in numbers), diagnosis, next step.

## Reference points

Baselines from `run_baselines.py` (100 episodes, seeds 0-99). They read the same observation and mask a learner reads.

| stage | random legal | greedy_pellet |
|---|---|---|
| reach_target | return 1.7, 8% wins | return 21, 100% wins, 241 frames |
| clear_pellets | return 60, 0% wins, eats 24% of pellets | return 264, 100% wins, 4104 frames |

A clean clear of `clear_pellets` scores 264 (244 pellets plus the +20 win bonus).

## Terms used below

- **PPO** (proximal policy optimisation): the learning algorithm. The agent plays episodes, then the network changes so moves that led to more reward become more likely, with a limit on how far one update can move it. We use the masked version from sb3-contrib, which gives illegal directions zero probability.
- **Network**: the function PPO trains. It maps an observation to one score per direction (the policy) and one value estimate. The algorithm and the network are separate choices.
- **MLP** (multi-layer perceptron): a stack of layers where every unit connects to every unit in the next layer. It sees its input as a flat list. The vector runs use two hidden layers of 64 units, 16,453 parameters in total (policy and value networks together).
- **CNN** (convolutional network): slides small filters across a grid, so it sees each cell with its neighbours and finds the same pattern anywhere on the map. The grid runs use `GridCNN` with 976,096 parameters. With the policy and value heads the whole network has 1,042,533, about 63 times the MLP.
- **Argmax and sampled evaluation**: argmax always takes the highest-probability move. Sampled draws a move from the probabilities, as PPO does while training.
- **Stall fraction**: the share of decisions that return to the tile Pac-Man was on two decisions earlier (the A-B-A-B bounce).

## How training works

`train.py` repeats one lap until the step budget runs out. A lap has three parts.

1. **Play.** 8 copies of the game run one after another, 512 decisions each, so a lap collects 4,096 decisions. At each decision the game builds the observation and the legal-move mask. The network turns the observation into probabilities over the legal directions, and the agent samples one. The game then runs until Pac-Man reaches the next tile centre (about 13 frames) and pays the reward: pellet +1, power pellet +2, ghost +4, life lost -10, win +20. Training scales rewards by 0.1.
2. **Score.** The network also outputs a value: its guess of the future reward from the current position. For each decision, the reward that actually followed is compared with that guess. A better outcome gives the move a positive advantage and a worse one a negative advantage. Reward far in the future counts for less (gamma 0.99).
3. **Adjust.** PPO changes the network so moves with positive advantage become more likely, moves with negative advantage less likely, and the value guesses more accurate. A clip limits how far one update can move the policy. The same 4,096 decisions are reused for 10 passes in batches of 256, then discarded.

Settings: learning rate 3e-4, GAE lambda 0.95, entropy coefficient 0.01 (a small reward for staying uncertain, which keeps exploration alive). A run of 2M decisions is about 490 laps.

**Evaluation.** Every 50,000 decisions the run pauses and tests the current network on the evaluation stage with seeds 1000 and up, which training never uses, and with real rewards. It scores two ways, argmax and sampled, and appends both to `curve.csv`. The best sampled return saves `best.zip`. The final network saves `model.zip`.

**Stages and resuming.** A stage is the game with parts switched off (`curriculum.py`). `--resume` loads an earlier model's weights onto a new stage, so the agent keeps what it learned. `--eval-stage` lets a run train on one stage and be judged on another, as the varied-starts run does.

| piece | job |
|---|---|
| Environment | the game as a loop: action in, observation and reward out |
| Mask | blocks impossible moves |
| Reward | the only teaching signal, with no hints about where to go |
| Network | MLP (vector) or CNN (grid); holds everything the agent has learned |
| PPO | the update rule |
| Evaluation | a scorecard on unseen seeds |

## Entry 1: the earlier DQN and PPO attempts (branch `main`)

### Implementation

Three separate setups, all in `pacman-v3/` on `main`.

| | A: `agent.py` | B: `DQNagent.py` | C: `DQNfromStableBaselines` |
|---|---|---|---|
| Algorithm | DQN-style, single network | DQN with replay and a target network | Stable-Baselines3 PPO, `MlpPolicy` |
| Game | `pacmanv6`: 4 ghosts, pixel movement | `pacmanNoGhostsTileMovement`: no ghosts, tile movement | same as B |
| Network | 13 -> 256 -> 5 | 12 -> 64 -> 64 -> 4 | SB3 default |
| State | raw x, y pixels, direction, pellet and power flags under Pac-Man, 4 ghost distances, 4 move flags | tile x, y, direction, pellet position, BFS distance to the pellet, 2 pellet-side signs, 4 move flags | tile and pellet features |
| Reward | pellet +10, power +50, death -100, +1 to +3 within 3 tiles of a pellet, -1 per ghost within 5 | closer to pellet +2, blocked move -5, pellet +100 | same as B |
| Episode | until death | ends on the first pellet; 100-step cap | same as B |
| Settings | gamma 0.9, lr 1e-3, batch 1000 per game end plus one update per step, memory 100k | gamma 0.99, lr 1e-4, batch 128, buffer 100k, epsilon 1.0 -> 0.01 (x0.995 per episode), 1000 episodes | 50,000 steps |

### Results

None survive. The scripts print scores to the console and write no log. `QNetwork.save()` runs after every episode and overwrites `dqnmodel.pth`, so the file holds the last episode, not the best. The repo holds four weight files with four input sizes (10, 12, 13, 15), which means at least four state definitions were trained. Nothing records which scored what.

I tried to replay the old no-ghost environment under random actions. `get_state()` raised `IndexError` on its move-flag line, which indexes `board[tileX][tileY+1]`, while `step()` indexes `board[tileY][tileX]`. A usable measurement of the old agents would need the old environment repaired first, so I have not made one.

### Causes found by reading the code

1. Setup B builds a target network and defines `update_target_network()`, but the training loop never calls it. Targets come from the random initial weights for the whole run.
2. Setup B marks the 100-step cap as `done=True`, the same flag as eating the pellet, so the learner cannot tell a timeout from a success.
3. The move flags in B use `board[col][row]` while the rest of the file uses `board[row][col]`. The pellet "vertical" and "horizontal" signs look swapped for the same reason.
4. In A the exploration floor line assigns `self.espilon`, a typo, so epsilon has no floor and keeps shrinking.
5. In B's environment, `get_state()` sets the "closer to pellet" flag as a side effect, `step()` reads it later, and `get_state()` runs three times per step. The +2 reward may compare a distance with itself. I could not run the old environment to confirm.
6. A has no target network. The same network produces the prediction and the target.
7. A feeds raw pixel coordinates (values up to about 700) into the network unscaled.

### Comparison

No numbers exist, so no quantitative comparison is possible. The PPO entries below start from the baselines instead. Design differences carried forward: a target-free learner became an on-policy one, the 100-step cap became a proper time limit (truncation), and state became a tested, scaled observation.

## Entry 2: MaskablePPO, vector observation, `reach_target`

### Implementation

`train.py` runs sb3-contrib MaskablePPO. The agent decides once per tile (about 13 frames). Illegal moves get a logit of minus infinity from the action mask.

- Observation: 60 floats in [-1, 1] (tile, direction, offset, open flags, nearest-pellet direction and distance by BFS, 4 ghosts, power, pellets left, lives).
- Rewards: pellet +1, power pellet +2, ghost +4, life lost -10, win +20. No shaping. Training scales them by 0.1.
- Network 64-64 MLP. 8 environments run one after another. n_steps 512, batch 256, 10 epochs, lr 3e-4, gamma 0.99, GAE lambda 0.95, entropy coefficient 0.01.
- Evaluation: seeds 1000+, real rewards, argmax actions.

### Results (seed 0, 300k steps, about 4 minutes)

| steps | win rate | mean frames |
|---|---|---|
| 20k | 36% | 1045 |
| 40k | 100% | 249 |
| 300k | 100% | 249 |

On 100 fresh episodes the best model wins 100% with 241.7 frames.

### Comparison

| | return | win rate | frames |
|---|---|---|---|
| random legal | 1.7 | 8% | 1444 |
| greedy_pellet | 21 | 100% | 241 |
| PPO vector | 21 | 100% | 241.7 |

The agent matches the hand-written agent after about 40k steps. The nearest-pellet slot in the observation points at the target, so this run shows that the environment, mask and rewards work. It does not show navigation skill.

## Entry 3: MaskablePPO, vector observation, `clear_pellets`

Setup as entry 2. Trained from scratch, 600k steps, 30 evaluation episodes.

### Results

Return 264 and 100% wins at every evaluation from the first one (50k steps). Frames 4104 (equal to greedy), then 4034 from 300k steps.

### Comparison

| | return | win rate | frames |
|---|---|---|---|
| random legal | 60 | 0% | hits the 7200 limit |
| greedy_pellet | 264 | 100% | 4104 |
| PPO vector | 264 | 100% | 4034 |

The agent matches greedy and clears the board 1.7% faster. Same caveat as entry 2: the observation names the direction to the nearest pellet. Without ghosts every episode repeats, so the 30 evaluations were one episode.

Versus entry 2: the first evaluation (50k steps) already showed full score, so the harder stage did not need more steps than entry 2's 40k by this measure. Entry 2 evaluated every 20k and this entry every 50k, so the gap is within one evaluation interval.

## Entry 4: MaskablePPO, grid observation, `reach_target`

### Implementation

Everything from entry 2 except the observation and network. The observation holds 10 layers of 31 x 28 (walls, pellets, power pellets, Pac-Man, dangerous ghosts, frightened ghosts, eaten ghosts, power left, lives, heading). It contains no direction, distance or path. A CNN (`GridCNN`, 976,096 parameters) reads it. Reason: the BFS hint in entries 2 and 3 hands the agent the algorithm, so this run removes it.

### Results (seed 0, 1M steps, about 40 minutes at 435 steps/s)

3% wins at 50k steps, flat until about 300k, 100% on the 30-episode check at 800k. On 100 fresh episodes the final model wins 99% (259.6 frames, one timeout); `best.zip` wins 98% (273.9 frames).

### Comparison with entry 2

| | vector | grid |
|---|---|---|
| steps to 100% | about 40k | about 800k (20x) |
| wins, 100 fresh episodes | 100% | 99% |
| frames per win | 241.7 | 259.6 (7% more) |
| training speed | about 2000 steps/s | 435 steps/s (4.6x slower) |
| wall time to solve | about 20 seconds | about 30 minutes |

The agent learns navigation from the map alone. It pays for the missing hint with 20x the steps and slightly longer routes.

## Entry 5: MaskablePPO, grid observation, `clear_pellets`

### Implementation

Entry 4 setup, resumed from the entry 4 weights, 2M more steps (about 75 minutes), 50 evaluation episodes every 50k steps.

**Curriculum-based training.** This is the first run that resumes from an earlier stage's weights, which is how the four stages in `curriculum.py` are meant to work: train an easy stage first, then carry the weights onto the next, harder one (`--resume`). Entries 2 to 4 started from scratch. The idea is that the agent keeps the navigation it learned on `reach_target` and builds on it.

### Results

No board cleared in any of the 40 deterministic evaluations (0% wins, every episode ran to the 7200-frame limit).

| deterministic evaluation | value |
|---|---|
| return range | 1 to 236 |
| median / mean | 57 / 78.7 |
| evaluations at 200 or higher | 4 of 40 |
| evaluations below 50 | 19 of 40 |
| best | 236 (96.7% of pellets), at 1.8M steps |
| final | 1 |

The curve swings between good and collapsed from one checkpoint to the next.

### Diagnosis

I replayed `best.zip` and the final model with argmax actions and with sampled actions.

| model | mode | outcome |
|---|---|---|
| best (236) | argmax | eats 236 pellets by step 309, then bounces A-B-A-B for the remaining 257 steps with 8 pellets left (nearest 7 tiles away) |
| best | sampled, 4 episodes | 2, 9, 2, 2 pellets left; return 247, 99.2% of pellets, 1 win in 4 |
| final | argmax | bounces between two tiles from step 0, 244 pellets left, nearest 1 tile away |
| final | sampled | 6, 9, 10, 26 pellets left |

Windowed over the whole episode, `best.zip` shows a bounce fraction of 0.00 to 0.04 until its last pellet, then 0.61 and 1.00. The stall starts when no pellet is near.

Also found: on a ghostless stage nothing is random, so all 50 argmax evaluation episodes were the same trajectory. Every pellet fraction in the curve is a multiple of 1/244. The argmax policy flips between playing and bouncing after small weight changes, so the curve overstates the instability and the sampled policy plays much better. Commit `26378b1` adds sampled evaluation and a stall counter.

**Forgetting.** Resuming did not keep the old skill. I ran the saved models on `reach_target` (100 fresh episodes), the stage the starting agent had solved:

| model | argmax wins | sampled wins |
|---|---|---|
| entry 4 agent (the starting weights) | 99% | 97% |
| entry 5 `best.zip` | 11% | 23% |
| entry 5 `model.zip` (final) | 2% | 8% |

Reaching a lone far pellet is the same skill the endgame needs, and clear_pellets training erased most of it. Training spends most of its steps on the early game, where pellets are close, and the endgame states give almost no reward signal, so nothing restores it. This shows forgetting, not that forgetting causes the endgame stall. One seed.

### Comparison with entries 3 and 4

| | vector clear_pellets | grid clear_pellets |
|---|---|---|
| steps to first full score | 50k | not reached (2M) |
| best argmax return | 264 | 236 |
| wins (argmax) | 100% | 0% |
| sampled best, 4 episodes | not measured | 247, 25% wins |

Entry 4 solved a task with one pellet in under a million steps. Entry 5 has 244 pellets and a far endgame: 40x more steps than the vector agent's first full clear, and still no stable clear.

### Next

Researcher shortlist: sampled evaluation (done), a small per-step cost (needs owner approval, it adds a reward term), varied starts (done, see entry 6), a separate value head.

## Entry 6: MaskablePPO, grid observation, `clear_pellets_varied`

### Implementation

Entry 5 setup with one change to the training stage. Training runs on `clear_pellets_varied`: each episode starts Pac-Man on a random reachable tile and keeps a random 20% to 100% of the pellets (`671e109`). Evaluation uses plain `clear_pellets`, with the sampled and argmax modes from `26378b1` and `--eval-stage` from `b5377da`. The run resumed from the entry 4 weights (the `reach_target` grid agent), as entry 5 did, for 2M steps (about 100 minutes), 50 evaluation episodes every 50k steps. One seed.

### Results

The average sampled win rate climbed in each block of five evaluations (250k steps):

| steps | 0-250k | 250-500k | 500-750k | 750k-1M | 1-1.25M | 1.25-1.5M | 1.5-1.75M | 1.75-2M |
|---|---|---|---|---|---|---|---|---|
| sampled wins | 0% | 2% | 4% | 30% | 27% | 49% | 76% | 96% |
| sampled return | 150 | 216 | 229 | 245 | 242 | 238 | 248 | 262 |
| argmax return | 97 | 69 | 79 | 80 | 89 | 135 | 150 | 158 |

The first 100% sampled evaluation came at 1.75M steps, and the 1.8M and 1.95M evaluations repeated it. `best.zip` is the 1.75M model (the best sampled return, with ties not replacing it). The argmax policy cleared the board in three evaluations (1.7M, 1.8M, 1.95M) and scored 68 at the end.

Fresh evaluation, 100 episodes on `clear_pellets` (seeds 1000 and up). Return, wins, mean frames:

| model | sampled | argmax |
|---|---|---|
| varied `best.zip` | 263.8, 99%, 4,271 | 242, 0%, 7,200 |
| varied `model.zip` (final) | 263.3, 97%, 4,877 | 68, 0%, 7,200 |

The argmax rows are one trajectory repeated, since the stage has no randomness.

### Comparison

| | return | wins | mean frames |
|---|---|---|---|
| greedy_pellet (uses the BFS hint) | 264 | 100% | 4,104 |
| entry 3, vector PPO (BFS hint, argmax) | 264 | 100% | 4,034 |
| entry 5, old grid `best.zip` (sampled) | 243.4 | 10% | 7,077 |
| entry 5, old grid final (sampled) | 237.6 | 3% | 7,144 |
| entry 6, varied `best.zip` (sampled) | 263.8 | 99% | 4,271 |
| entry 6, varied final (sampled) | 263.3 | 97% | 4,877 |

- The grid agent now clears the board 97% to 99% of the time under sampling with no pathfinding hint, against 3% to 10% for the old run on the same metric. Its routes are 4% slower than the BFS-hinted greedy agent (4,271 frames against 4,104).
- The sampled stall fraction fell from 0.13 to 0.20 (entry 5) to 0.06 (best) and 0.12 (final).
- The earlier 4-episode replay of the old best model showed 1 win in 4. The 100-episode figure is 10%, which shows how little 4 episodes can say.
- Cost against entry 3: the vector agent reached full score in 50k steps. This agent took about 1.75M, 35 times as many.

### Forgetting

The same `reach_target` re-test as entry 5 (100 episodes, argmax and sampled wins):

| model | argmax | sampled |
|---|---|---|
| entry 4 (starting weights) | 99% | 97% |
| entry 5 best / final | 11% / 2% | 23% / 8% |
| entry 6 best / final | 16% / 26% | 47% / 61% |

The varied run kept more of the one-pellet skill, but still lost much of it. It also cleared the full board, so the endgame stall went away without recovering the old `reach_target` score. This weakens the reading in entry 5 that the stall came from forgetting the lone-pellet skill. The data does not say what removed it.

### Diagnosis

The only training change from entry 5 is the varied stage, so the improvement points to varied starts and thinned boards: they put sparse, scattered endgame states in front of the agent from step 0. The gains came late (wins above 50% only after 1.4M steps). Open points: one seed, no ablation of random start against thinning, and the argmax policy still stalls at many checkpoints. The model saved as best stalls under argmax and clears under sampling, so run it with sampling.

### Next

Test seeds and the two varied-start parts separately. Then `one_ghost`, resuming from this agent, against the bars of 249 (greedy_pellet) and 271 (greedy_flee). Cheap ideas for the argmax instability: a moving average of the weights, a trail plane, a reversal cost (new reward term, needs owner approval).

## Entry 7: ablation of the varied stage (random start only, thinned board only)

### Implementation

Entry 6 mixed two changes: a random start tile and a board with 20% to 100% of the pellets. This entry splits them into two stages (`352d116`): `clear_pellets_random_start` (random start, full board) and `clear_pellets_thinned` (fixed start, random thinning). Everything else matches entry 6: grid observation, resumed from the entry 4 weights, 2M steps, evaluation every 50k steps on plain `clear_pellets` (50 episodes), seed 0. Both runs trained at once with 8 torch threads each, about 5.5 hours in all.

Predictions made before the runs: the owner expected random start to beat thinning. The orchestrator expected thinning to do at least as well as random start, since it shows the sparse endgame directly.

### Results

Average sampled win rate per block of five evaluations (250k steps):

| steps | 0-250k | 250-500k | 500-750k | 750k-1M | 1-1.25M | 1.25-1.5M | 1.5-1.75M | 1.75-2M |
|---|---|---|---|---|---|---|---|---|
| random start only | 0% | 2% | 12% | 21% | 26% | 51% | 38% | 54% |
| thinned only | 0% | 8% | 5% | 24% | 63% | 56% | 30% | 45% |
| entry 6, both | 0% | 2% | 4% | 30% | 27% | 49% | 76% | 96% |

Both ablations reached about 50% wins by 1.25M to 1.5M steps, then dropped back. Neither held 90% or better for long. Over the last ten evaluations (1.55M to 2M) the means were:

| run | sampled wins | sampled return | stall fraction |
|---|---|---|---|
| random start only | 46% | 238 | 0.22 |
| thinned only | 37% | 218 | 0.25 |
| entry 6, both | 86% | 255 | 0.11 |

Fresh evaluation, 100 episodes on `clear_pellets`. Return, wins, mean frames:

| model | sampled | argmax |
|---|---|---|
| random start `best.zip` (1.8M) | 260.9, 86%, 5,085 | 264, 100%, one trajectory |
| random start final | 130.5, 5%, 7,080 | 85, 0% |
| thinned `best.zip` (1.6M) | 263.8, 99%, 4,339 | 28, 0% |
| thinned final | 255.9, 74%, 5,930 | 7, 0% |

### Comparison

- The full varied run (entry 6) stayed above 90% sampled wins from 1.75M steps to the end, and its final model won 97%. The random-start final model won 5% and the thinned final model 74%. Each part alone clears the board at its best checkpoint, but only the combination stays there.
- Thinned `best.zip` matches entry 6 `best.zip` on the sampled numbers (99% wins, 263.8 return, 4,339 frames against 4,271). Its argmax policy stalls completely (28).
- Random start `best.zip` is the only model so far whose argmax policy clears the board (264, 100%). That is one trajectory, so it says little, but the best argmax result so far came from the random-start run.
- The prediction check: the owner's guess (random start beats thinning) holds on the last-ten-evaluation means (46% against 37% wins) and on the argmax best model. It fails on the final models (5% against 74%) and on the best sampled models (86% against 99%). The orchestrator's guess (thinning at least as good) holds on those last two comparisons and fails on the first two. With one seed and 50 episodes per point, the evidence does not separate them.

### Forgetting

The `reach_target` re-test (100 episodes, argmax and sampled wins):

| model | argmax | sampled |
|---|---|---|
| entry 4 (starting weights) | 99% | 97% |
| entry 6 best / final | 16% / 26% | 47% / 61% |
| random start best / final | 0% / 6% | 15% / 15% |
| thinned best / final | 5% / 11% | 31% / 51% |

Thinning kept more of the single-pellet skill than random start did. That fits the idea that boards with few pellets rehearse the old task. Entry 6, with both, kept the most.

### Diagnosis

Neither part explains entry 6 alone. Each ablation learns the task and then loses it again (the best checkpoints sit at 1.6M and 1.8M, the finals are worse), while the combination stayed stable once it got there. Random start gives variety in where the agent begins, thinning gives variety in how many pellets remain, and together they cover more of the state space the agent meets. Open points: one seed per run, 50-episode evaluations (a 94% score and a 54% score came one eval apart in the random-start run), and a final model that is often worse than `best.zip`.

### Next

Keep the combined varied stage as the base. The failure-state idea (restart from endgames the best model failed, mixed with full-board training) stays on the list, as do seeds and `one_ghost`. A moving average of the weights targets the swing between neighbouring checkpoints.

## Entry 8: MaskablePPO, grid observation, `one_ghost_no_power` (first ghost stage)

### Implementation

New stage `one_ghost_no_power` (`7867982`): one ghost, 3 lives, power pellets off, so the ghost is always dangerous and power pellets pay +1. The owner chose this order (avoid ghosts first, eat them later) after pointing out that avoidance and ghost-eating pull in opposite directions. Both runs resumed from the entry 6 `best.zip`, used the grid observation and trained and evaluated on this stage (50 episodes every 50k steps, seed 0). The curve now records the game-over rate (`6567d66`).

- Run A: standard rewards (death -10), stopped by the owner at 1.3M of 2M steps after 27 evaluations, because the curve had not moved.
- Run B: a training-only death cost of -50 (`96cf359`, trains at -5 after the 0.1 scale), 500k steps. Evaluation always uses the real -10.

Bars from `run_baselines.py` (100 episodes) on this stage:

| agent | return | wins | game over | frames |
|---|---|---|---|---|
| greedy_pellet (ignores ghosts) | 194 | 37% | 63% | 3,356 |
| greedy_flee (position only) | 259 | 98% | 2% | 4,417 |

### Results

Neither run learned to avoid the ghost. Averages over each run's evaluations (sampled mode):

| run | return | game over | stall fraction | evaluations with any win |
|---|---|---|---|---|
| A, death -10 (27 evals) | 138 | 88% | 0.28 | 3 |
| B, death -50 (10 evals) | 101 | 91% | 0.33 | 0 |

Run A's return stayed between 100 and 160 from 50k steps to 1.3M. The first evaluation scored 152 with 90% game over.

Fresh evaluation, 100 episodes on `one_ghost_no_power`. Return, wins, game over, mean frames:

| model | sampled | argmax |
|---|---|---|
| entry 6 `best.zip`, no ghost training | 137.9, 14%, 85%, 3,646 | 123.9, 0%, 91% |
| run A `best.zip` | 154.7, 0%, 87%, 4,789 | 175.1, 0%, 78% |
| run B `best.zip` | 120.9, 0%, 83%, 4,924 | 133.7, 0%, 75% |
| run B final | 104.4, 0%, 90%, 4,651 | 124.3, 0%, 75% |

### Comparison

- The agent that had never seen a ghost already scored 138 with 14% wins. 1.3M steps of ghost training raised sampled return by about 17 points and wins fell from 14% to 0%.
- Both trained agents sit under greedy_pellet (194, 37% wins), a script that never looks at the ghost, and far under greedy_flee (259, 98%).
- The stall fraction here (0.2 to 0.4) is higher than in the ghostless varied run (0.04 to 0.19). The agent bounces between two tiles often, and a ghost that hunts Pac-Man punishes standing still.
- The -50 death cost made the result worse (return 101 against 138, stall 0.33 against 0.28). The "dying is too cheap" suspect does not explain the flat curve.

### Diagnosis

The data rules one thing out and leaves the rest open. `greedy_flee` survives 98% using ghost position alone, so the information needed is in the observation, and a larger death cost did not push the agent to use it. Candidate causes, none tested:

1. The ghost plane marks one cell at tile resolution with no heading or sub-tile offset. `greedy_flee` reads exact offsets.
2. The A-B-A-B bounce. A stalled agent lets the ghost close in, so the same endgame habit costs lives here.
3. The agent has no pellet direction hint, so it spends long stretches searching while the ghost approaches.
4. One seed, one run.

### Next

Options for the owner, each a design change: a danger plane (tiles within 2 of a dangerous ghost), which hands the agent part of what `greedy_flee` computes; a ghost heading plane or stacked frames; a reversal or per-step cost (the owner suggested a reversal cost earlier, and it is an open decision); an easier ghost (slower or released later) as an extra curriculum step.

## Entry 9: MaskablePPO, grid observation, corridor drills mixed with full-board ghost episodes

### Implementation

The owner proposed short head-on encounters to force the agent to dodge, since a full-board episode gave one death per 130 decisions or so against one encounter per 23 in a drill.

- Drill stage `corridor_drill` (`f97a57d`): one ghost, one life, power off, 300 frames. Pac-Man and the ghost start 4 to 8 tiles apart in one straight corridor, facing each other, from either end. The owner approved 23 corridors; training uses 18 and `corridor_drill_test` holds out 5. A random 20% to 100% of the pellets stay.
- The ghost holds its line until it reaches Pac-Man's start tile (`e154954`). Without that rule, carrying straight on led to a collision in as few as 55% of drills on one corridor. The first run on the old drills (`runs/drill_mix_s0`) stopped after one evaluation (return 140, game over 96%).
- Mix (`638fc76`): 4 of 8 environments run the drill and 4 run `one_ghost_no_power_varied`, so each gets half the steps.
- Resumed from the entry 6 `best.zip`, grid observation, standard rewards, 2M steps in 2 h 4 min, seed 0. Evaluation every 50k steps (50 episodes) on `one_ghost_no_power`, `corridor_drill_test` and `clear_pellets`.

### Results

Sampled averages per block of evaluations (250k steps; the first block has five, from 50k):

| steps | 0-250k | 300-500k | 550-750k | 800k-1M | 1.05-1.25M | 1.3-1.5M | 1.55-1.75M | 1.8-2M |
|---|---|---|---|---|---|---|---|---|
| ghost board return | 139 | 115 | 115 | 135 | 120 | 161 | 161 | 140 |
| ghost board game over | 92% | 96% | 90% | 86% | 85% | 71% | 63% | 78% |
| held-out drill deaths | 56% | 52% | 47% | 39% | 48% | 44% | 41% | 46% |
| `clear_pellets` wins | 24% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |

`best.zip` is the 1.75M model.

100-episode evaluation on `one_ghost_no_power` (seeds 1000 and up). Return, wins, game over:

| model | sampled | argmax |
|---|---|---|
| starting agent (entry 8) | 137.9, 14%, 85% | 123.9, 0%, 91% |
| `best.zip` | 175.0, 0%, 59% | 193.1, 0%, 32% |
| final | 145.6, 0%, 69% | 157.8, 0%, 57% |

The `best.zip` rows lean optimistic: the run picked that checkpoint on the first 50 of these seeds. Entries 6 to 8 share this overlap.

Drill death rates. Training corridors use 200 episodes, held-out corridors 100:

| agent | training corridors (sampled / argmax) | held-out corridors (sampled / argmax) |
|---|---|---|
| starting agent | 60% / 55% | 49% / 49% |
| `best.zip` | 18% / 11% | 52% / 39% |
| final | 20% / 12% | 42% / 38% |
| greedy_pellet (ignores the ghost) | 58% | 45% |
| greedy_flee | 17% | 11% |

### Comparison

- Against entry 8: argmax game over on the ghost board fell from 78% (run A `best.zip`) to 32%, and argmax return rose from 175 to 193. Sampled return rose from 155 to 175 and sampled game over fell from 87% to 59%.
- Against the bars: `best.zip` under argmax matches greedy_pellet's return (194) with half its game-over rate (32% against 63%), but wins 0% against 37%. greedy_flee stays far ahead (259, 98% wins, 2% game over).
- On training corridors the agent went from 55-60% deaths to 11-20%, level with greedy_flee (17%).
- On held-out corridors it moved from 49% to 38-52%. greedy_flee dies in 11%.

### Forgetting

100 episodes each. `clear_pellets` shows sampled wins and return; `reach_target` shows argmax and sampled wins.

| model | `clear_pellets` | `reach_target` |
|---|---|---|
| entry 6 `best.zip` (starting agent) | 99%, 263.8 | 16% / 47% |
| `best.zip` | 0%, 210.8 | 3% / 9% |
| final | 0%, 189.5 | 2% / 11% |

The agent lost the full clear within the first 250k to 300k steps, although half its steps ran on a full-board stage (with a ghost). It still eats 86% of the pellets (`best.zip`) before the time limit. Argmax on `clear_pellets` stalls (stall fraction 0.78 and 0.94).

### Diagnosis

The agent can learn to dodge from this observation and reward: it matched greedy_flee on the corridors it trained on. The skill did not carry to 5 corridors it had never drilled. A likely cause, not tested: `GridCNN` flattens its last feature map into one linear layer, so the network can learn a separate response for each place on the board. The full-board gain may come from the trained corridors, which cover most of the maze; no run isolates that. One seed, 5 held-out corridors.

### Next

Options for the owner, each a design change: a view centred on Pac-Man, so a dodge learned in one place applies in others; drills on random straight segments instead of 18 fixed ones; the junction drills from decision 22; a larger share of `clear_pellets` episodes to recover the full clear.
