# Plan: making the game usable for reinforcement learning

Approved by the owner on 2026-11-19, including the four decisions below. Work happens on
branch `rl-env` (from `game-only`), in small, tested commits. Update the status column as
stages land.

## Starting point
`pacman-v3/pacmanGame.py` is ~740 lines of procedural code: ~20 top-level variables, a
`Ghost` class that draws itself inside its constructor, `lifeLost()` returning a 26-value
tuple, and a loop that ends the program on game over (`pygame.quit()`). Ghost AI uses the
global `random` (seedable). The win condition is commented out; `initBoard = boards.copy()` is
a shallow copy so the maze cannot be restored. `tiles.py` / `movement.py` are clean and
tested (about 100 tests across 4 files).

## Decisions (approved)
1. **Interface:** decision-point control. The agent chooses a direction only when Pac-Man is
   centred in a tile; invalid directions are masked (`tiles.can_turn`). One env step runs
   frames until the next decision point or an event (death, ghost eaten, win).
   The human-input queue/forgiveness stays a human convenience, not part of the agent API.
2. **First observation:** a compact feature vector (player tile and direction, valid-move
   mask, nearest-pellet direction/distance, ghost relative positions/directions/states, power
   timer). A multi-channel grid comes later.
3. **Learner:** Gymnasium + Stable-Baselines3 (masked-action PPO from sb3-contrib). The first
   attempt hand-rolled its learner and failed. New dependencies need the owner's OK when added.
4. **Process:** lean mode (see `~/.claude/orchestration.md`): developer agent for the stage 2
   and 5 code, reviewer only on logic stages, short reports, fresh session per stage group.

## Stages
| # | Stage | Done when | Status |
|---|---|---|---|
| 1 | **Golden traces**: record seeded full-game runs (ghosts, deaths, power pellets) as a reference | the same inputs reproduce the same trace; test added | **done** (63ac606; `test_golden_trace.py`, 2 scenarios, ~1.5 s; gap: no scenario reaches a ghost revive) |
| 2 | **Split logic from drawing, extract state**: ghosts become plain data + logic with drawing moved out; player state object; `lifeLost()` tuple becomes a reset method; loop body becomes `tick()`; `pacmanGame.py` becomes a thin pygame front-end | golden traces unchanged, game plays the same, all tests pass | **done** (6a977a3 revive scenario, c2f7726 ghosts.py, d6e0e73 Player + persistent ghosts + one collision loop, 8253283 `game.py` `Game.tick()` + thin front-end; golden unchanged; 8 suites green) |
| 3 | **Episode rules**: `reset(seed)`, per-instance `random.Random`, deep-copied maze, game over as a terminal state, win when all pellets eaten | tests for reset determinism, game over, win | **done** (aa2d19c per-instance `Game.rng` + seed, 076873b own maze copy + `Game.reset(seed)`, 4cf5f6b game over terminal on the fatal frame, da194ac win terminal state; golden unchanged; test_game 25, test_game_play 32) |
| 4 | **Headless and fast**: no window/fonts/images for logic, no 60 fps limit; measure frames/second before setting any target | logic runs with no display; throughput measured and recorded | **done** (7302de5 `bench_throughput.py` + numbers: tick ~85k fps, reset ~4.7k/s, see "Stage 4 measurements"; 8102602 `test_headless.py`; no game code changed; ghost `time.sleep(30)` in Inky error branch flagged for owner) |
| 5 | **`PacmanEnv` (Gymnasium)**: decision-point stepping (owner re-confirmed on 2026-11-19: the agent decides only at tile centres, no queued turns, no mid-corridor reversal; the earlier frame-skip idea was dropped), `Discrete(4)` + `action_masks()`, 60-float feature observation, event rewards (pellet, power pellet, ghost eaten, death, win; NO distance shaping), terminated vs truncated (time limit), `info` | Gymnasium `check_env` passes; same seed gives identical runs; random-agent smoke test | **done** (69ab4f7 skeleton, 1d5eb2c observation `features.py`, 5693aa7+bd94ed8 decision-point stepping, 711f255 step guard, fdda542 mask `action_mask.py`, c5e93f3 rewards, aab87eb inert steps after terminal, e22e41e `test_env_api.py`; golden unchanged; ~5k env steps/s with random legal actions; see "Stage 5 notes") |
| 6 | **Curriculum switches**: ghosts 0-4, single target vs all pellets, power pellets on/off, lives | configs for the four stages: reach target; clear pellets no ghosts; one ghost; full game | **done** (3e4e43f `GameConfig` + game switches, ec37123 observation/env for any config + `curriculum.py` presets, b90e1dd review fixes; golden unchanged; see "Stage 6 notes") |
| 7 | **Baselines then training**: random and simple heuristic agents to calibrate rewards; then masked PPO on stages 1-2 | learning curves rise above the baselines | **in progress**: baselines done (d4b8949 `baselines.py`, 55a5871 `run_baselines.py`; see "Stage 7 baselines"); 0484904 `train.py`; masked PPO solves reach_target (see "Stage 7 training"); reach_target and clear_pellets solved; one_ghost, full_game not trained yet |

## Stage 4 measurements
`python pacman-v3/bench_throughput.py` (one Windows box, so only compare runs on the same
machine; random presses on ~1 frame in 10, 30k ticks, reset at game over):
- `Game.tick()`: about 83k-90k frames/s over 4 runs, roughly 1,400-1,500x real time (60 fps).
- `Game.reset(seed)`: about 4.4k-5.1k resets/s (dominated by `copy.deepcopy` of the maze).
- Hotspot: ghost BFS. `bfs` is called in only ~5% of ticks but takes ~43% of tick time
  (0.135 s of 0.335 s in a 10k-tick profile); the rest is spread thinly (ghost `update`,
  `refresh`, `check_collisions`). No optimisation is needed at this speed.
- Caveat: random play dies early (~20 episodes per 30k ticks), so this is not a full-maze
  average; a long-surviving agent would mix in more pellet/ghost-chase frames.
- `ghosts.py` uses `time` only for `time.sleep(30)` in Inky's "bfs found no path" error
  branch (a kept oddity from the original). It does not affect determinism, and speed
  only if that branch fires, which it did not in these runs. It would freeze a training
  worker for 30 s, so consider removing it before long RL runs.

## Stage 5 notes
- One env step = press the action once, tick until Pac-Man is centred in a tile again (12 frames vertical, 13 sideways; a blocked move returns at once). It ends early on life lost; ghost eaten is only recorded in `info["events"]`. `max_frames` (default 7200) truncates; `max_step_frames` is a bug guard that raises.
- Mask: direction legal iff the neighbour tile is open (gate and void closed). Reversing is legal; "keep going" into a wall is illegal. Never all-False (tested on every open tile). An illegal action is not an error: a perpendicular one is ignored, an illegal reverse makes him face the wall and stop.
- Observation: 60 floats in [-1, 1] (tile, direction, tile offset, open flags, nearest-pellet direction and distance, four ghosts, power left, pellets left, lives). Rewards: pellet +1, power pellet +2, ghost +4, life lost -10, win +20 (`REWARDS`, to be calibrated in stage 7).
- Gamma and `max_frames` are per decision step now (steps vary from ~1 to 13 frames); retune in stage 7.
- Known quirks: `check_env` is run with `skip_render_check=True` (no render modes). Steps after a terminal state are inert (reward 0).

## Stage 6 notes
- `GameConfig(num_ghosts, lives, power_pellets, pellets)` (`config.py`); defaults equal the normal game. `Game(board, seed, config)`; `PacmanEnv(config=...)`.
- Ghosts 0-4 come in id order (blinky, pinky, inky, clyde); absent ghosts are all-zero slots in the observation. `power_pellets=False` turns them into normal pellets. `pellets="single"` leaves one target pellet (seeded, reachable, not on the start tile; eating it wins), and removes all power pellets.
- Presets in `curriculum.py` (`STAGES`, `make_env(name)`): `reach_target` (0 ghosts, 1 life, no power, single), `clear_pellets` (0 ghosts, 1 life, no power, all), `one_ghost_no_power` (1 ghost, 3 lives, no power: plain avoidance first), `one_ghost` (1 ghost, 3 lives, power), `full_game` (4 ghosts, 3 lives, power). Their `max_frames` and the `REWARDS` are placeholders for stage 7.
- A scripted agent following the observation's nearest-pellet direction wins `reach_target` on 10 of 10 seeds.
- Varied starts (opt-in, default off, only with `pellets="all"`): `GameConfig(random_start=True)` puts Pac-Man, centred, on a random walkable tile reachable (BFS) from the normal start (never the cage or void, and with ghosts never within 8 path steps, through the gate, of a ghost's starting tile); `pellet_keep_min=m` keeps a random fraction Uniform(m, 1) of the pellets (at least 1, none on the start tile). Both draw from the game's seeded rng after the ghosts, so default games and the golden traces are unchanged.
- Why: on plain `clear_pellets` nothing is random, so late-game states (few, far-away pellets) are rarely practised and the grid agent bounces A-B-A-B near the end. Preset `clear_pellets_varied` (random_start, keep_min 0.2) is for TRAINING only; judge on `clear_pellets`. `run_baselines.py` leaves out the training-only and drill stages. Preset `one_ghost_no_power_varied` is `one_ghost_no_power` with both options (training only).
- Ablation presets (training only): `clear_pellets_random_start` (random start tile, all pellets) and `clear_pellets_thinned` (normal start, random 20-100% of pellets). `clear_pellets_varied` turns both options on and took the grid agent from ~10% to 99% wins; these two switch on one each, to show which one does the work.
- Corridor drills (`drills.py`, `GameConfig(drill="train"|"test")`, 1 ghost, all pellets): each episode picks a corridor (18 training, 5 held out: 3, 4, 13, 20, 21), the end Pac-Man starts at, and a gap of 4 to min(8, length-1) tiles; Pac-Man and the ghost face each other, 20-100% of pellets are kept. In drills only, the ghost holds its line (no turning) until it stands on Pac-Man's starting tile, then behaves normally (`Ghost.hold_tile`; cleared on arrival, if the ghost is eaten, and by `reset()`). So an agent that keeps going straight always meets it; without the hold the ghost often turned off at a side opening (the straight-on baseline died in only 55-100% of episodes per corridor). Presets `corridor_drill` and `corridor_drill_test` (1 life, no power, 300 frames). `drill_corridor=n` forces one corridor; `run_drills.py` prints death rates per corridor. Junction-meeting drills are not built.

## Stage 7 baselines
`python pacman-v3/run_baselines.py` (100 episodes, seeds 0-99; agents use the same observation and mask as a learner). Return mean (win rate), frames per episode:
| stage | random legal | greedy_pellet | greedy_flee |
|---|---|---|---|
| reach_target | 1.7 (0.08 win), 1444 fr, 92% hit the 1500 limit | 21 (1.00), 241 fr, p95 418 | same |
| clear_pellets | 60 (0.00), eats 24% of pellets, hits 7200 limit | 264 (1.00), 4104 fr every time | same |
| one_ghost | 3 (0.00), always dies | 249 (0.80) | 271 (1.00), p95 4524 fr |
| full_game | -8 (0.00), always dies, 1273 fr | 217 (0.40) | 269 (0.90), p95 5423 fr |
- Greedy agents prove the observation holds what is needed to play well: a trained agent has to beat 264-271 on one_ghost/full_game to be better than a few lines of hand-written rules.
- Reward scale: a clean clear returns about +264 (244 pellet points, +20 win); a death is only -10 and all three lives lost is about -30. Death is cheap next to the pellet sum, and returns this large want normalising (reward scaling or VecNormalize) for PPO.
- `max_frames`: reach_target 1500 is 3.6x the greedy p95 (fine). clear_pellets 7200 is 1.75x (fine). full_game 7200 is only 1.3x the greedy_flee p95 of 5423: raise it (e.g. 10000) before judging a learner there.
- Decisions pending for the training slice: reward scaling, death penalty size, `max_frames` for the ghost stages.

## Stage 7 training
`python pacman-v3/train.py --stage S --timesteps N --out runs/NAME` (MaskablePPO, 8 envs run one after another in one process, rewards scaled by 0.1 for training; evaluation on seeds 1000+ with the real rewards). Runs and weights go in git-ignored `runs/`.
- **Evaluation is now two-mode.** `curve.csv` keeps its first five columns (the deterministic, argmax evaluation) and appends `sampled_mean_return`, `sampled_win_rate`, `sampled_pellet_fraction`, `sampled_mean_frames` (actions sampled from the policy, fixed torch seed) and `stall_frac_det` / `stall_frac_sampled` (share of decisions that return to the tile of two decisions earlier: the A-B-A-B bounce). `best.zip` is now chosen on `sampled_mean_return`. Earlier curves are deterministic-only: on ghostless stages (reach_target, clear_pellets) nothing is random, so those were effectively one episode repeated (n=1), and the argmax policy can flip between playing well and bouncing after tiny weight changes. `--load-and-eval` prints both modes.
- **reach_target, seed 0, 300k steps (~4 min):** 100% wins from the 40k-step evaluation onwards (the 20k evaluation: 36% wins). On 100 fresh episodes the best model wins 100% with 241.7 frames on average, the same as `greedy_pellet` (241). The first stage is solved: environment, mask, observation and reward plumbing work end to end.
- Caveat: reach_target is easy (the nearest-pellet slot points at the target), so this proves the pipeline, not that the agent can handle ghosts.
- **clear_pellets, seed 0, 600k steps, trained from scratch (not from the reach_target weights):** 100% wins and return 264 at every evaluation from the first one (50k steps) onwards; frames 4104 (same as the greedy baseline), and 4034 from 300k steps (about 2% faster than greedy). It clears the maze with no ghosts as well as the hand-written agent. Evaluations used 30 episodes on seeds 1000+. Note: with no ghosts every run is the same ordering of pellets, so this stage mostly tests route planning, not generalisation.
- Next: one_ghost, the first stage with a threat (bars to beat: greedy_pellet 249 / 80% wins, greedy_flee 271 / 100%).
- **Grid observation (no hint), reach_target, seed 0, 1M steps (~40 min):** `obs_mode="grid"` gives the agent the maze as 10 layers of 31x28 (walls, pellets, power pellets, Pac-Man, dangerous/frightened/eaten ghosts, power left, lives, heading) with no pathfinding, direction or distance anywhere, read by a small CNN (`cnn_policy.py`, about 976k parameters; training ~435 steps/s vs ~2,000 for the vector version). It went from 3% wins at 50k steps to 100% on the 30-episode check at 800k (flat and slow until ~300k, then a fast climb). Re-evaluated on 100 fresh episodes: final model 99% wins, 259.6 frames (one timeout); best.zip 98%, 273.9 frames. So the agent learns navigation from the map alone, about 20x more steps than the vector agent (which needed ~40k and got 241.7 frames) and with slightly less efficient routes. The 30-episode checks always use the same seeds 1000-1029, so `best.zip` is chosen on those; the 100-episode figures are the fairer ones. One seed only.
- **Grid, clear_pellets (details in `docs/research-log.md`, entries 5 and 6).** Resumed from the reach_target grid agent. Plain `clear_pellets` training (2M steps) never stabilised: the argmax curve swung between 1 and 236 and no board was cleared, because the stall (A-B-A-B bounce once the last pellets are far) and a deterministic evaluation that replays one trajectory. Training on `clear_pellets_varied` (random start, 20-100% of the pellets; judged on plain `clear_pellets`, 2M steps) fixed it under sampling: fresh 100 episodes, 99% wins, return 263.8, 4,271 frames (greedy_pellet: 264, 4,104 frames), with no pathfinding hint. The argmax policy still stalls on `best.zip`, so run it with sampling.
- Next on the grid: the ghost stages (resume from this agent), seeds, and an ablation of random start vs thinned pellets.
- Then full_game (to beat greedy_flee 269). Raise full_game `max_frames` first (greedy_flee p95 is 5423 of 7200).

## Risks
- Stage 2 is the bulk and the riskiest (ghost AI tangled with globals and drawing). Golden
  traces are the guard: refactor in small steps, compare traces after each.
- Never-eaten ghosts can end up 1 px off the tile grid after a power pellet (ghost speed 1
  during power flips y parity). Fix in stage 2 or 3, before training depends on ghost behaviour. **Deferred past stage 3** (not fixed; owner to decide when).
- `Ghost.centerx/centery` are set only in `__init__` and go stale within a frame.
- The first attempt's failures to avoid: state features and rewards timed differently from the
  action, a target network that never updated, exploration that collapsed, truncation treated
  as termination.
- Cost: each stage is several agent runs. Check usage before starting a big run.

## Not in scope yet
Grid/CNN observation, reward shaping beyond events, multi-level play, the side tunnel (it is
unreachable on this board).
