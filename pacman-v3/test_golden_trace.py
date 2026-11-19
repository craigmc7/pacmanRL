"""Golden traces: the real game, seeded and scripted, compared frame by frame to a reference.

    python pacman-v3/test_golden_trace.py             # compare against pacman-v3/golden/traces.json
    python pacman-v3/test_golden_trace.py --record    # EXPLICITLY regenerate the reference

Why: stage 2 of docs/rl-plan.md refactors the game's logic out of the drawing
script. The refactor must not change behaviour, and "it still looks right" is
not proof. These traces are the proof: same seed + same keys must give the
same state on every single frame.

Setup: reuses the headless harness in test_game_play.py, which seeds the global
`random` (ghost AI uses it) with 0 before running the game, so runs repeat.

Format: one JSON file; per scenario, one row per frame (trace[0..frames]) with
the columns in FIELDS. Full rows rather than hashes, so a failure can name the
exact frame and field, and a deliberate change shows up as a readable git diff.
Cost: about 90 KB for ~900 frames, one row per line.

Only `--record` writes the file. Never regenerate it to make a failing test
pass unless the behaviour change is intended and you can explain it.
"""
import json
import os
import sys
import unittest

from test_game_play import play, GHOSTS, RIGHT, LEFT, UP, DOWN  # noqa: F401  (sets up paths/pygame)

GOLDEN_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden", "traces.json")

FIELDS = (["x", "y", "dir", "queued", "score", "lives", "power", "ghostspeed"]
          + [f"{g}_{f}" for g in GHOSTS for f in ("x", "y", "dead", "box", "dir")])

# Pac-Man starts at row 23, col 14 heading right. Keys are pressed during the
# frame after trace[k]; turns are queued and taken at the first open junction.
SCENARIOS = {
    # Waits at the bottom of column 21 until a ghost reaches him: loses a life (~frame 350).
    "death": {
        "frames": 400,
        "presses": {0: [UP], 24: [RIGHT], 95: [DOWN]},
    },
    # Up column 15, right along row 20, down column 26 to the power pellet at
    # row 23 (~frame 228), then back up and round into column 21, where frightened
    # Blinky is eaten (~frame 333).
    "power_and_ghost_eaten": {
        "frames": 480,
        "presses": {0: [UP], 24: [RIGHT], 135: [DOWN], 236: [UP], 250: [LEFT], 300: [DOWN]},
    },
    # Same route, played longer: Blinky (eaten ~frame 333) returns to the cage, revives
    # (~frame 483: dead off, box on, dangerous again) and walks out; 200+ frames after.
    # Covers the revive code (dead_move), which the shorter scenario ends before reaching.
    "ghost_eaten_and_revives": {
        "frames": 700,
        "presses": {0: [UP], 24: [RIGHT], 135: [DOWN], 236: [UP], 250: [LEFT], 300: [DOWN]},
    },
}


def run_scenario(spec):
    """Play the real game; return one row (list of ints) per frame."""
    extra = {}

    def grab(k, ns):                  # fields the harness trace does not record
        extra[k] = (ns["game"].power, ns["game"].ghostspeed)

    trace = play(spec["frames"], presses={int(k): v for k, v in spec["presses"].items()}, on_frame=grab)
    rows = []
    for k, s in enumerate(trace):
        row = [s["x"], s["y"], s["dir"], -1 if s["queued"] is None else s["queued"],
               s["score"], s["lives"], int(extra[k][0]), extra[k][1]]
        for g in GHOSTS:
            gx, gy, dead, box, gdir = s["ghosts"][g]
            row += [gx, gy, int(dead), int(box), gdir]
        rows.append(row)
    return rows


def first_difference(name, got, want):
    """None if equal, else a message naming the first differing frame and field."""
    for k in range(min(len(got), len(want))):
        if got[k] != want[k]:
            i = next(i for i in range(len(FIELDS)) if got[k][i] != want[k][i])
            return (f"scenario {name!r}: first difference at frame {k}, field {FIELDS[i]!r}: "
                    f"got {got[k][i]}, golden {want[k][i]}")
    if len(got) != len(want):
        return f"scenario {name!r}: {len(got)} frames played, golden has {len(want)}"
    return None


def record():
    data = {"fields": FIELDS,
            "scenarios": {n: {"frames": s["frames"], "presses": {str(k): v for k, v in s["presses"].items()},
                              "rows": run_scenario(s)} for n, s in SCENARIOS.items()}}
    os.makedirs(os.path.dirname(GOLDEN_PATH), exist_ok=True)
    with open(GOLDEN_PATH, "w", encoding="utf-8") as f:     # one row per line: readable diffs
        f.write('{"fields": ' + json.dumps(FIELDS) + ',\n "scenarios": {\n')
        parts = []
        for n, sc in data["scenarios"].items():
            body = ",\n".join("   " + json.dumps(r, separators=(",", ":")) for r in sc["rows"])
            parts.append(f'  {json.dumps(n)}: {{"frames": {sc["frames"]}, '
                         f'"presses": {json.dumps(sc["presses"])}, "rows": [\n{body}\n  ]}}')
        f.write(",\n".join(parts) + "\n }}\n")
    print(f"recorded {sum(len(s['rows']) for s in data['scenarios'].values())} frames to {GOLDEN_PATH}")


def col(rows, name):
    return [r[FIELDS.index(name)] for r in rows]


class GoldenTrace(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(GOLDEN_PATH, encoding="utf-8") as f:
            cls.golden = json.load(f)
        cls.runs = {n: run_scenario(s) for n, s in SCENARIOS.items()}

    def test_golden_file_matches_the_scenarios_defined_here(self):
        self.assertEqual(self.golden["fields"], FIELDS)
        for n, s in SCENARIOS.items():
            self.assertEqual(self.golden["scenarios"][n]["frames"], s["frames"])
            self.assertEqual(self.golden["scenarios"][n]["presses"], {str(k): v for k, v in s["presses"].items()})

    def test_traces_match_the_golden_reference_frame_by_frame(self):
        for n in SCENARIOS:
            msg = first_difference(n, self.runs[n], self.golden["scenarios"][n]["rows"])
            self.assertIsNone(msg, msg)

    def test_scenarios_really_contain_a_death_a_power_pellet_and_a_ghost_eaten(self):
        # Guards against the golden going trivial (e.g. keys no longer reaching the pellet).
        d = self.runs["death"]
        lives = col(d, "lives")
        self.assertEqual((lives[0], lives[-1]), (3, 2), "no death in the death scenario")
        self.assertEqual(sum(col(d, "power")), 0)
        p = self.runs["power_and_ghost_eaten"]
        power, lives = col(p, "power"), col(p, "lives")
        self.assertEqual(power[0], 0)
        self.assertEqual(power[-1], 1, "power pellet never eaten")
        self.assertEqual(set(lives), {3}, "died in the power scenario")
        eaten = [k for k in range(1, len(p)) if any(p[k][FIELDS.index(g + "_dead")] and not p[k - 1][FIELDS.index(g + "_dead")]
                                                    for g in GHOSTS)]
        self.assertTrue(eaten, "no ghost was eaten")
        self.assertGreater(eaten[0], power.index(1), "ghost eaten before the power pellet")

    def test_a_eaten_ghost_returns_to_the_cage_and_revives(self):
        r = self.runs["ghost_eaten_and_revives"]
        dead, box, lives = col(r, "blinky_dead"), col(r, "blinky_box"), col(r, "lives")
        eaten = dead.index(1)
        revived = dead.index(0, eaten)
        self.assertEqual(set(lives), {3}, "died in the revive scenario")
        self.assertEqual(box[revived], 1, "revived ghost is not marked dangerous (box)")
        self.assertGreater(len(r) - revived, 150, "too few frames after the revive")
        self.assertEqual(sum(dead[revived:]), 0, "ghost eaten again after reviving")

    def test_first_difference_names_frame_and_field(self):
        a = [[0] * len(FIELDS) for _ in range(3)]
        b = [list(r) for r in a]
        b[2][FIELDS.index("lives")] = 9
        self.assertIn("frame 2, field 'lives'", first_difference("t", b, a))
        self.assertIsNone(first_difference("t", a, a))


if __name__ == "__main__":
    if "--record" in sys.argv:
        record()
    else:
        unittest.main(verbosity=2)
