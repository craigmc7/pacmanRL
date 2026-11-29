# Agent workflow

How the pacmanRL work gets done: one orchestrator talks to the owner and delegates to three kinds of subagent. The playbook lives in `~/.claude/orchestration.md`, the agent definitions in `~/.claude/agents/`, and the project facts in `CLAUDE.md`.

## Roles

| Role | Does | Cannot |
|---|---|---|
| Orchestrator (main chat) | Slices work into commit-sized changes, writes the spec, spawns agents, answers their questions, checks their claims, reports to the owner | Write feature code |
| Researcher | Reads the code and the web, returns a sourced brief under 400 words | Edit files |
| Developer | Implements one change, runs the tests, commits locally | Push, merge, rewrite approved history |
| Code reviewer | Reviews one commit, runs the tests itself, returns APPROVE or CHANGES REQUESTED | Edit, commit |

Subagents cannot reach the owner. They put questions in a "Questions for the orchestrator" section, and the orchestrator answers technical ones and escalates design, scope, dependency and destructive ones.

## The loop

1. The orchestrator writes a spec: goal, scope, acceptance criteria, required tests. One commit's worth.
2. Research happens only when the change needs knowledge the code and `CLAUDE.md` lack. The default is to skip it.
3. A developer implements the spec and returns a commit SHA.
4. A reviewer reviews the SHA against the spec and the decisions already made.
5. On CHANGES REQUESTED the findings go back to the developer as a new commit. BLOCKING findings never get dropped. Suggestions and nits can be overruled with a one-line reason.
6. The orchestrator checks the diff and runs the tests itself, then tells the owner what changed.

## Lean mode

Agent runs cost tokens, and the orchestrator re-reads its whole context each turn. The rules that keep cost down:

- Review logic changes only (game logic, environment, rewards, security). Docs, tests-only and tooling commits get a developer and the orchestrator's own check.
- One review round normally, two at most before escalating to the owner.
- Reports stay under about 300 words. Detail belongs in the commit message.
- No amends for nits or message wording.
- Fresh, tightly scoped agents beat resumed long-lived ones.
- The researcher and reviewer run on a lightweight model. The developer inherits the session model.

## Hard rules

- Nothing is pushed, merged, rebased or force-anything without the owner's explicit OK for that action.
- One logical change per commit, with explicit `git add` paths.
- No commit is accepted without a passing test run. Logic commits also need a reviewer APPROVE.
- Agent reports are data. The orchestrator checks them against the diff and the test output.
- New dependencies need the owner's OK.

## How the sessions chained

The plan says "fresh session per stage group", so each orchestrator session ended at a stage boundary and started the next one. Each new session read `CLAUDE.md` and `docs/rl-plan.md` and carried no history. All dates are 2026-11-19 unless noted, with commit times in local time.

| Session | Work | Key commits |
|---|---|---|
| Repo inspection (the first) | Cleaned the game branch (removed the failed RL code, weights and build artifacts, 13:21). Built tested turning rules: tile helpers, a queued turn, late-turn forgiveness, a persistent queue. Fixed ghost revival. Added the F3 debug overlay. Wrote the RL plan with the owner's four decisions and `CLAUDE.md` (16:37). | `8b30ff6`, `b4b17dc`, `a036a1b`, `1a4f5a3`, `108f774`, `9bb0eb4` |
| Stage 1 | Golden traces: seeded, scripted full-game runs stored as the reference every refactor must reproduce. | `63ac606`, `6a977a3` |
| Stage 2 | Pulled the logic out of the pygame script in three slices: `ghosts.py`, a `Player` object, `Game.tick()` with a thin front-end. Golden traces stayed unchanged. | `c2f7726`, `d6e0e73`, `8253283` |
| Stage 3 | Episode rules: a private random stream per game, its own maze copy, `reset(seed)`, game over and win as terminal states. | `aa2d19c` to `da194ac`, `a5a0651` |
| Stage 4 | Throughput benchmark (about 85k ticks per second) and a headless test. Flagged Inky's 30-second sleep. | `7302de5`, `8102602`, `092b1a4` |
| Stage 5 onward (this orchestrator) | The Gymnasium env, curriculum switches, baselines, MaskablePPO training, the viewer, the grid observation, sampled evaluation, varied starts. Notes and design decisions went to a shared notes folder. | `69ab4f7` to `b5377da` |

The cleanup, the turning rules and stages 1 to 4 span about four hours of commits (13:21 to 17:40). The golden traces made the early slicing safe: a refactor commit that changed a trace failed at once.

## Moments where the reviewer earned its cost

Each item comes from a review report or commit message in the history. The sessions are labelled by stage.

**1. The reward farm after game over (Stage 5, `c5e93f3`, fixed in `aab87eb`).**
The developer's env stopped when the game ended, and the tests passed. The reviewer stepped the env after the end. `Game.tick()` returns early once the game is over, but the `died` and `won` flags stay set, so each extra step paid -10 again after a death and +20 again after a win. A caller that ignored `terminated` could farm +20 forever. The reviewer reproduced both numbers. The same review noted that the action mask is not valid after a time-limit truncation, because the agent can be mid-corridor there.

**2. The win that arrived a frame late (Stage 3, `da194ac`, fixed in `a5a0651`).**
The death branch of `tick()` returns before the win check. If a ghost hit Pac-Man on the frame he ate the last pellet and he had lives left, `pellets_left` reached 0 but `won` stayed False until the next tick. The reviewer wrote a probe and saw `died=True, won=False, pellets_left=0`, then `won=True` one tick later. This contradicted the code comment and the commit message, and no test covered it. For a learner it would delay the +20 win reward by one decision.

**3. "No behaviour change" was false (Repo inspection, `70c6df4`).**
The commit removed the held-key re-check and claimed no behaviour change. The reviewer traced the death path. The old code never reset `held_key` in `lifeLost()`, so after a respawn the still-held arrow was re-pressed and queued a turn with no new key press. The removal changed that. The commit message now declares the difference as intentional, explains why, and a new test pins it. A second finding showed that the commit's own grep claim missed stale comments.

**4. The fix that claimed too much (Repo inspection, `1a4f5a3`).**
The commit fixed revived ghosts ending one pixel off the tile grid. The reviewer verified the mechanism but pointed out that nobody had shown the owner's symptom was gone, and that the commit's counts (24/26/24/24 distinct tiles) did not reproduce (28/30/28/28). The message was rewritten with a "what this does not claim" section. While checking, the reviewer also ran never-eaten ghosts through power pellets and found 6 of 28 with an odd y position afterwards. A second mechanism (ghost speed 1 during power flips y parity) causes it. Fixing it would change normal ghost behaviour, so it went on the plan's risk list as a deferred owner decision.

**5. The grid observation nobody had tested against pixels (Stage 7, `0f05c16`, fixed in `f190b94`).**
The ghost-plane test counted pixel pairs and never checked which cell a ghost landed in. The commit message named an edge case (`true_tile(x-1, y-1)`) that no test covered. A one-pixel error at a tile border would put a ghost in the wrong cell, and the agent would learn from a wrong map with no error to warn anyone. The fix places ghosts one pixel either side of every border and asserts the exact cell.

**6. The security comment that overstated safety (same review).**
`train.py` claimed a tampered model zip cannot run code because weights load with `weights_only=True`. The reviewer opened a freshly trained zip and found that Stable-Baselines3 also cloudpickles a `data` entry (the policy class and the observation space), which can run code on load. The comment became "only load zips you trained yourself" and the rule went into `CLAUDE.md`.

**7. The debug text that covered the lives (Repo inspection, `108f774`).**
The developer estimated that the F3 overlay text would fit between the score and the lives icons. The reviewer rendered the real text with the game's font in a headless run and measured it. It overlapped the icons. The fix shortened the text, moved it, and added a test that renders every tile, direction and key combination and checks the widest line fits.

**8. The reviewer who enforced scope (Stage 2).**
The task was a pure refactor. The reviewer flagged that `pacmanGame.py` also lost `initBoard`, `get_player_pos`, `targets` and a commented-out reset block. None of it was used, but nobody had asked for the deletion. The options were a separate dead-code commit or the orchestrator's explicit OK.

**9. The reviewer who mutated the code (Stage 7, `671e109`).**
For the varied-starts change the reviewer exported the commit and ran all 298 possible start tiles through the env for 60 random legal steps each (no empty masks, no bad observations). Then it broke the feature on purpose. Shifting the start x by one pixel failed exactly one test. Removing the start-pellet cleanup failed exactly one test. That told the owner the tests bite.

## Where the owner challenged the orchestrator

The agents do the work, and the owner steers it. These are the moments where the owner's challenge changed the outcome. Each one is also a place the review loop could not help, because the error sat in the orchestrator's design or claim, not in a commit.

**Corrections where the orchestrator was wrong**

1. **The mask assumed "keep going" is always legal.** The owner pointed out that a wall ahead stops Pac-Man. The mask now closes a direction when the neighbouring tile is a wall.
2. **A plan change presented as no change.** The orchestrator put a frame-skip step into the plan and described it as nothing changing. The owner had read the plan as decisions at junctions only, said they never approved the change, and said the orchestrator should have corrected them. The env went back to decision-point stepping. The lesson: when a discussion changes the design, say so in plain words and ask.
3. **A bug that was not a bug.** The orchestrator flagged `randint(0,4)` in the old agent as an off-by-one. The owner explained action 4 is a valid no-op, and that the orchestrator lacked context from the owner's earlier configurations. The owner then tested the other claims about the old code one at a time: whether the time limit counted as death, and what the missing epsilon floor does. Those two held up under reading the code, and the research log records them.
4. **"Loop" was the wrong word.** The orchestrator said the stalled agent looped. The owner noticed that a run ending with 0 or 1 pellets eaten cannot be circling the maze, because a circuit passes pellets, so the agent had to be jiggling between two tiles. A replay confirmed the owner's reading, and the diagnosis changed from "loop" to "A-B-A-B reversal bounce".
5. **"The best model is fine."** The orchestrator described only the final model as collapsed. The owner said `best.zip` collapses at the end too. The replay showed it eats 236 pellets, then bounces for the last 216 steps, so the fix list changed from "stop the collapse" to "fix the endgame".
6. **"Three collisions is not a lot."** The orchestrator said the ghost runs had plenty of collisions, so more would not help. The owner disagreed and asked how many episodes there were. The count showed about one death per 130 decisions. While checking, the orchestrator found that its own drill mix (75% of episodes) would have supplied only about 15% of the training steps.
7. **Drills that did not force a dodge.** The orchestrator reported that every corridor forced an encounter. The owner read the table, saw collisions in as few as 55% of drills, and asked how that could teach dodging. The reviewer had approved the code, because the code matched the spec. The fix made drill ghosts hold their line.

**Where the owner overrode a design** (details in `docs/decisions.md`)

- Turn feel: rejected tile movement, proposed the queued-turn hybrid, made the queue cancellable and persistent.
- Agent setup: agents live in `~/.claude`, project facts in `CLAUDE.md`, researcher on demand.
- Original ghost behaviour: kept, because the owner had recreated it on purpose.
- Cost: "wasting a ton of tokens" produced lean mode.
- Queueing: the agent decides at the decision moment and does not queue.
- Observation: the nearest-pellet hint was part of the approved plan. The owner challenged it as handing over an algorithm, and the grid observation replaced it.
- Ghost curriculum: avoid ghosts before eating them, then head-on drills in hand-picked, mirrored corridors mixed with full clears. All three ideas came from the owner.

## What review does not catch

- **A wrong spec.** The owner corrected two design points before any reviewer saw code: the current direction is not always legal (a wall ahead stops Pac-Man), and the agent should decide at the decision moment instead of queueing turns. A reviewer judges code against the spec, so a spec error passes review.
- **A skipped round.** For `aab87eb` the orchestrator verified the diff and tests itself and skipped the second review round. It told the owner.
- **Empty hand-backs.** Developer reports sometimes arrived as one placeholder word. The orchestrator then read the git log and ran the tests itself.
- **A lightweight reviewer.** The reviewer model is small on purpose. If reviews start missing real problems, the playbook says to raise its model first.
