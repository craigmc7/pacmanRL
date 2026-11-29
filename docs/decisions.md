# Owner decisions

Decisions the owner made after a problem or choice came up, with the context that led to them. It leaves out the times the owner approved a recommendation with no discussion (installing dependencies, "yes, start training"). The orchestrator's own choices live in the commit messages and `docs/rl-plan.md`.

Entries 2, 3, 4, 6, 10, 11, 12 and 14 are overrides: the owner rejected or reshaped what the orchestrator proposed or had already built. The corrections where the orchestrator was simply wrong are in `docs/agent-workflow.md`, under "Where the owner challenged the orchestrator".

## Phase 1: the game (2026-11-19, first session)

**1. A game-only branch to learn from.**
The old project failed, and the owner wanted to understand the game code by watching it get rebuilt. Decision: a new branch with only the game code, built in small commits with teaching comments and messages. This became `game-only`.

**2. How turning should feel.**
Problem: a human cannot time a turn when the current direction is still open as well, and the same timing problem would hit an agent. The first proposal was tile-by-tile movement. The owner rejected it because it felt choppy and asked for pixel movement to stay smooth. Instead the owner proposed a hybrid in the style of RuneScape: keep pixel movement, track a true tile, and queue a requested turn from that tile. Two more owner rules followed:
- The queue must be cancellable. A later press replaces it until the turn happens.
- An invalid queued turn stays queued while Pac-Man keeps moving, so a turn can be queued early and might never fire.

The owner also asked whether holding a key would still feel right under the queue, and let the developer commit freely as long as the game was played to validate each change, with the owner testing the last one. Outcome: queued, persistent turns with a 6-pixel late-turn forgiveness.

**3. The agent team.**
The owner defined the setup: this chat as the orchestrator, plus a researcher, a developer and a reviewer, with the owner talking only to the orchestrator. Two corrections shaped it:
- The agent definitions belong in `~/.claude`, and the project facts in a context file (`CLAUDE.md`).
- The orchestrator decides whether research is needed. The researcher and reviewer run on a lightweight model, and the reviewer checks that a commit made the requested change and nothing more.

**4. What counts as original ghost behaviour.**
The owner reported that eaten ghosts moved wrongly after reviving. The investigation also showed that revived ghosts are dangerous during power. The owner confirmed that part is original game behaviour they had recreated, so it stayed. The fix covered only the one-pixel grid drift.

**5. The debug overlay.**
The overlay began as a subagent trial on its own branch. The owner asked whether it was worth pushing or dropping. The orchestrator offered to keep it (port it onto the current game and push), and the owner chose that. The owner also asked for separate views behind the F3 switch: player data (tile, x, y, direction), ghost data and the hitbox dots.

**6. Cost.**
The owner said they were worried about wasting tokens. That produced lean mode: review only logic changes, short reports, one review round, fresh agents.

**7. Is the game ready for RL, and what is the plan.**
The owner asked whether the game was usable for reinforcement learning and chose to have a plan written first. The owner then approved all four decisions in it: decision-point control with action masking, a feature-vector observation first, Gymnasium with Stable-Baselines3 and masked PPO, and the lean agent process.

**8. Fresh session per stage.**
The owner asked what a fresh session meant, then chose to start a new session for each stage group. The sessions have chained that way since.

**9. Branches.**
The owner asked for pushes to `game-only` on GitHub and for the old branches to be deleted. After asking to push to `main`, the owner corrected that within a minute to the game branch. At that point nothing from `rl-env` had been pushed (see decision 19).

## Phase 2: the RL environment (2026-11-19 to 2026-11-20)

**10. Moves into a wall are not always legal.**
The mask design assumed the current direction was always legal. The owner pointed out that a wall ahead stops Pac-Man, so "keep going" must be masked there. Outcome: a direction is legal only if the neighbouring tile is open.

**11. Decide at the decision moment, not by queueing.**
Problem: the human queue rules would let an agent queue turns and get lucky. The owner said the agent should decide at the decision moment, because an AI can do that better than a human.

**12. Junctions only, not frame-skip.**
A frame-skip step (a fixed number of frames per decision) entered the plan during the discussion of decision 11. The owner had read the plan as unchanged ("I thought the agent only made decisions at junctions") and said they never approved the change. The orchestrator should have flagged it. Given the choice, the owner chose "junctions only". Outcome: one env step runs until Pac-Man is centred in a tile, with no queue and no reversal mid-corridor.

**13. Curriculum before training.**
The owner asked whether the remaining steps had to finish before training could start. After the answer, the owner chose to build stage 6 (the curriculum switches: ghost count, lives, power pellets, single target) first.

**14. No pathfinding hints.**
Question: is giving the agent the direction of the nearest pellet cheating? The owner reasoned that the agent was learning a search algorithm instead of the game, and that most games do not hand over a BFS. The owner asked for the agent to see the map and work out where it is and where the reward is. Outcome: the grid observation (10 layers of 31 x 28) and a CNN. Results are in `docs/research-log.md` entries 4 and 5.

**15. Training the harder stage.**
After the grid agent solved the one-pellet task, the owner asked whether the `clear_pellets` run could be set up better before the first attempt. The owner approved the orchestrator's plan, and the run that followed continued from the `reach_target` weights instead of starting over.

**16. What to do about the unstable grid agent.**
The grid agent never stabilised on `clear_pellets`. The owner's questions steered the diagnosis: whether the bounce came from pellets being gone (partly), and whether the best model collapses too (it does, in the endgame). The owner also asked for the researcher to look for fixes. The shortlist had four changes, and the owner chose them in order:
- Sampled evaluation first, after asking for the idea to be explained.
- Varied starts next, over a per-step cost.

**17. Learn avoiding ghosts before eating them.**
The orchestrator planned `one_ghost` with power pellets on. The owner asked whether power-pellet eating and ghost avoidance should arrive together, since the two behaviours pull in opposite directions. The orchestrator agreed and proposed a stage with one ghost and power pellets off. The owner asked whether to turn power off or to drop the ghost-eating reward. Removing power won, because it leaves ghosts always dangerous and needs no new reward term. The stage is `one_ghost_no_power` (`7867982`), and baselines on it are in `docs/research-log.md` entry 8.

**18. Test a bigger death cost.**
The first `one_ghost_no_power` run stayed flat for 1.3M steps: the agent lost all lives in 82% to 92% of episodes, under the 63% of the ghost-blind `greedy_pellet` script. The orchestrator offered two suspects, a small death cost and a missing ghost heading, then checked what `greedy_flee` reads. It reads ghost position only, so heading dropped down the list. The owner stopped the run and chose a training-only death cost of -50 over the default -10. Evaluation keeps -10, so results stay comparable.

**19. Make `rl-env` the main branch.**
The owner asked whether `rl-env` should become `main`, with the old `main` kept as a legacy branch. The history was one line (old `main`, then `game-only`, then `rl-env`), so `main` moved by fast-forward with no force-push. The old code sits on `legacy-dqn` at `989e7c9`. Pushed on 2026-11-24: `legacy-dqn`, `rl-env`, and `main` at `523f071`.

**20. Encounter drills to teach dodging.**
After the flat ghost runs, the owner proposed short drills: Pac-Man and the ghost start close and facing each other, each lasts a few seconds, and full clears stay in the mix so pellet collection survives. The orchestrator answered that collisions were not scarce, about three per episode. The owner replied that three is not many and asked for the episode count. The numbers showed one death per 130 decisions or so, against one encounter per 23 in a drill. Checking this also exposed the orchestrator's error: 75% drill episodes would have given about 15% of training steps. Outcome: half the training steps come from drills, run as 4 of 8 parallel environments.

**21. Hand-picked corridors, mirrored.**
The owner suggested about 20 fixed spawn scenarios, one per corridor, in place of random spawns. The orchestrator warned that 20 fixed setups invite memorising. The owner added that Pac-Man should start from either side, so the same corridor appears mirrored. The orchestrator drew 23 corridors on the maze, 5 held out for testing, and the owner approved them. Random ghost gap and pellet thinning stay in (`f97a57d`).

**22. Meeting at a corner.**
The owner proposed a second drill where Pac-Man and the ghost reach a junction at the same time. The orchestrator marked 16 junctions. The owner chose to build the corridor drills first and leave the junctions for later.

**23. Drill ghosts hold their line.**
The owner noticed that carrying straight on caused a collision in as few as 55% of drills on one corridor (78% on average), while the goal was near 100% so the agent has to dodge. The orchestrator had overstated that every corridor forced an encounter. The cause was the ghost turning off at side openings. Of four options, the owner chose a drill-only rule: the ghost keeps its direction until it reaches Pac-Man's starting tile, then behaves as usual (`e154954`). The first training run on the old drills was stopped after one evaluation.

## Open decisions

- **Per-step cost.** A small time cost would make stalling expensive. It adds a reward term, which the plan says to avoid, so it needs the owner's OK.
- **Best-model selection.** Sampled return now picks `best.zip`. The orchestrator treated "implement the first change" as covering this. The owner has not confirmed it.
- **Ghost drift.** Never-eaten ghosts can end up one pixel off the tile grid after a power pellet (6 of 28 in one test). The fix would change ordinary ghost behaviour. It waits for the owner.
- **`full_game` limit.** The 7200-frame limit is only 1.3 times the slowest greedy run. It needs raising before training on that stage.
