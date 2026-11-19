"""Plays the REAL game (pacmanGame.py) headless with scripted key presses.

    python pacman-v3/test_game_play.py        (run from anywhere; it changes into the repo root)

Why this exists: pacmanGame.py is a script that starts its game loop on
import, so unit tests cannot call its functions. Instead this harness runs the
actual file but replaces three things:

  * pygame.time.Clock  -> a fake whose tick() does not sleep. The game calls
                          tick() once at the top of every frame, so we use it
                          to record the game's state and to stop after N frames.
  * pygame.event.get   -> returns the key presses we scripted for that frame.
  * (SDL dummy video)  -> no window is opened.

Frame numbering: `trace[k]` is the game state after k frames have been
processed (trace[0] is the starting state). A key listed under `k` is pressed
during the frame that follows trace[k].
"""
import os
import random
import sys
import unittest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import pygame  # noqa: E402
import debug_overlay  # noqa: E402
import game as game_module  # noqa: E402

RIGHT, LEFT, UP, DOWN = 0, 1, 2, 3
KEY = {RIGHT: pygame.K_RIGHT, LEFT: pygame.K_LEFT, UP: pygame.K_UP, DOWN: pygame.K_DOWN}


GHOSTS = ("blinky", "pinky", "inky", "clyde")


class _Stop(Exception):
    pass


def play(frames, presses=None, releases=None, on_frame=None, source_path=None,
         raw_keys=None, stats=None):
    """Run pacmanGame.py for `frames` frames. Returns a list of state snapshots.

    presses   {k: [direction, ...]}  KEYDOWN events delivered in the frame after trace[k]
    releases  {k: [direction, ...]}  KEYUP events, same timing
    on_frame  callback(k, namespace) run when trace[k] is taken, e.g. to move a ghost
    raw_keys  {k: [pygame.K_F3, ...]}  KEYDOWN events for any key constant, same timing
    stats     optional dict; gets stats["overlay_draws"] = number of debug_overlay.draw calls
    source_path  run a different copy of the game (used to compare against the old code)
    """
    source_path = source_path or os.path.join(HERE, "pacmanGame.py")
    presses = presses or {}
    releases = releases or {}
    raw_keys = raw_keys or {}
    trace = []
    ns = {"__name__": "__main__", "__file__": os.path.join(HERE, "pacmanGame.py")}
    calls = {"n": 0}

    class FakeClock:
        def tick(self, *_):
            k = calls["n"]
            calls["n"] += 1
            trace.append({
                "x": ns["game"].player.x, "y": ns["game"].player.y, "dir": ns["game"].player.direction,
                "queued": ns["game"].player.queued_turn, "score": ns["game"].score, "lives": ns["game"].lives,
                # per-ghost state, keyed by name: x, y, dead, box, direction
                "ghosts": {g: (gh.x, gh.y, gh.dead, gh.box, gh.direction)
                           for g, gh in zip(GHOSTS, ns["game"].ghosts)},
            })
            if on_frame:
                on_frame(k, ns)
            if k >= frames:
                raise _Stop()
            return 16

    def fake_event_get(*_):
        k = calls["n"] - 1            # the frame following trace[k]
        events = [pygame.event.Event(pygame.KEYDOWN, key=KEY[d]) for d in presses.get(k, [])]
        events += [pygame.event.Event(pygame.KEYDOWN, key=key) for key in raw_keys.get(k, [])]
        events += [pygame.event.Event(pygame.KEYUP, key=KEY[d]) for d in releases.get(k, [])]
        return events

    # Count overlay draws. The game calls debug_overlay.draw through the module,
    # so wrapping the module attribute works; a fresh counter per play() call
    # and the finally-block restore mean nothing leaks between tests.
    overlay_draws = {"n": 0}
    real_draw = debug_overlay.draw

    def counting_draw(*args, **kwargs):
        overlay_draws["n"] += 1
        return real_draw(*args, **kwargs)

    real_clock, real_get = pygame.time.Clock, pygame.event.get
    pygame.time.Clock, pygame.event.get = (lambda: FakeClock()), fake_event_get
    debug_overlay.draw = counting_draw
    # A game that ends calls pygame.quit(), which invalidates the overlay's cached
    # Font (using it later crashes pygame). The real game exits right after, so only
    # a harness that starts several games in one process has to drop the cache.
    debug_overlay._cache.clear()
    old_cwd = os.getcwd()
    os.chdir(ROOT)                    # the game loads assets relative to the repo root
    sys.modules.pop("board", None)    # fresh maze: the game eats pellets out of it
    # The ghosts' random stream belongs to the Game now (Game.rng), and pacmanGame.py builds
    # Game(boards) unseeded. Force seed 0 for the run; Random(0) gives the same numbers the
    # old global random.seed(0) did, so the golden traces stay valid.
    real_init = game_module.Game.__init__
    game_module.Game.__init__ = lambda self, board, seed=None: real_init(self, board, seed=0)
    try:
        with open(source_path, encoding="utf-8") as f:
            source = f.read()
        try:
            exec(compile(source, source_path, "exec"), ns)
        except _Stop:
            pass
    finally:
        game_module.Game.__init__ = real_init
        pygame.time.Clock, pygame.event.get = real_clock, real_get
        debug_overlay.draw = real_draw
        if stats is not None:
            stats["overlay_draws"] = overlay_draws["n"]
        os.chdir(old_cwd)
    return trace


class GamePlay(unittest.TestCase):
    def test_starts_centred_on_a_tile(self):
        t = play(1)
        self.assertEqual((t[0]["x"], t[0]["y"]), (364, 552))
        self.assertEqual(t[0]["lives"], 3)

    def test_runs_right_and_stops_centred_against_the_wall(self):
        t = play(120)
        self.assertEqual((t[120]["x"], t[120]["y"]), (546, 552))   # column 21, centred
        self.assertEqual(t[120]["lives"], 3)

    def test_eating_pellets_scores_ten_each(self):
        t = play(120)
        self.assertGreater(t[120]["score"], 0)
        self.assertEqual(t[120]["score"] % 10, 0)

    def test_tap_a_little_early_turns_up_at_the_junction(self):
        # Press UP at k=3 (x=370): the gap above column 15 is the next junction.
        t = play(60, presses={3: [UP]})
        self.assertEqual(t[3]["queued"], None)                     # not yet pressed
        self.assertEqual(t[4]["queued"], UP)                       # queued, still heading right
        self.assertEqual(t[4]["dir"], RIGHT)
        self.assertEqual((t[13]["x"], t[13]["y"]), (390, 552))     # arrives centred on column 15
        self.assertEqual((t[14]["x"], t[14]["y"], t[14]["dir"]), (390, 550, UP))
        self.assertEqual(t[14]["queued"], None)
        for k in range(14, 60):                                    # then glides straight up its lane
            self.assertEqual(t[k]["x"], 390)

    def test_pressing_too_early_is_remembered_and_fires_at_the_first_open_gap(self):
        # At k=0 he is centred on column 14 whose top is a wall: UP is not
        # possible yet but stays queued. A real tap: the key comes back up.
        t = play(60, presses={0: [UP]}, releases={1: [UP]})
        self.assertEqual(t[1]["queued"], UP)
        self.assertEqual((t[14]["x"], t[14]["y"], t[14]["dir"]), (390, 550, UP))
        self.assertEqual(t[14]["queued"], None)

    def test_queue_can_be_cancelled_by_pressing_the_current_direction(self):
        t = play(60, presses={3: [UP], 8: [RIGHT]})
        self.assertEqual(t[4]["queued"], UP)
        self.assertEqual(t[9]["queued"], None)
        self.assertEqual({s["y"] for s in t}, {552})

    def test_a_blocked_press_replaces_the_queue(self):
        t = play(80, presses={3: [UP], 8: [DOWN]},                 # wall below column 15
                 releases={4: [UP], 9: [DOWN]})
        self.assertEqual(t[4]["queued"], UP)
        self.assertEqual(t[9]["queued"], DOWN)
        self.assertEqual({t[k]["y"] for k in range(0, 40)}, {552})  # sails past column 15
        self.assertEqual(t[40]["queued"], DOWN)                     # and DOWN is still waiting
        turn = next(k for k, s in enumerate(t) if s["dir"] == DOWN)
        self.assertEqual(t[turn]["x"], 18 * 26)                     # for the first open gap

    def test_reverse_is_immediate(self):
        t = play(30, presses={3: [UP], 8: [LEFT]})
        self.assertEqual(t[9]["dir"], LEFT)
        self.assertEqual(t[9]["queued"], None)
        self.assertLess(t[10]["x"], t[9]["x"])

    def test_releasing_a_key_does_not_cancel_the_queue(self):
        # The old code reset the pending direction on ANY key release.
        t = play(40, presses={3: [UP]}, releases={5: [UP]})
        self.assertEqual(t[6]["queued"], UP)
        self.assertEqual(t[14]["dir"], UP)

    def test_holding_up_from_the_start_turns_at_the_first_gap(self):
        # UP goes down at k=0 where it is blocked, and stays held. At the next
        # junction (column 15) the persistent queue (UP queued at k=0) is performed.
        t = play(60, presses={0: [UP]})
        self.assertEqual((t[14]["x"], t[14]["y"], t[14]["dir"]), (390, 550, UP))

    def test_holding_down_carries_on_to_the_first_open_gap(self):
        t = play(80, presses={0: [DOWN]})
        self.assertEqual({t[k]["y"] for k in range(0, 50)}, {552})   # stays on the row...
        turn = next(k for k, s in enumerate(t) if s["dir"] == DOWN)
        self.assertEqual(t[turn]["x"], 18 * 26)                      # ...then turns down at column 18

    def test_letting_go_before_the_gap_comes_into_reach_still_turns(self):
        # DOWN is queued at k=0 and released at k=20, long before column 18
        # comes into reach. The queue is persistent: he still turns there.
        t = play(80, presses={0: [DOWN]}, releases={20: [DOWN]})
        turn = next(k for k, s in enumerate(t) if s["dir"] == DOWN)
        self.assertEqual(t[turn]["x"], 18 * 26)

    def test_a_slightly_late_tap_still_turns(self):
        # Column 15's centre is reached at k=13. Tap UP 1-3 frames after it
        # (2-6 px late): he still turns, and ends up centred in the corridor.
        for late in (1, 2, 3):
            with self.subTest(frames_late=late):
                k = 13 + late
                t = play(60, presses={k: [UP]}, releases={k + 1: [UP]})
                self.assertEqual(t[k + 1]["dir"], UP)
                self.assertEqual(t[k + 6]["x"], 390)               # eased back onto column 15
                self.assertLess(t[40]["y"], 552)                   # and is going up the corridor

    def test_a_tap_four_frames_late_misses_this_gap_but_stays_queued(self):
        # 8 px past column 15 is outside the window: no turn there. UP stays
        # queued; the next open UP is column 21, where he turns instead.
        t = play(120, presses={17: [UP]}, releases={18: [UP]})
        self.assertEqual({t[k]["y"] for k in range(0, 40)}, {552})
        self.assertEqual(t[30]["queued"], UP)
        turn = next(k for k, s in enumerate(t) if s["dir"] == UP)
        self.assertEqual((t[turn]["x"], t[turn]["queued"]), (21 * 26, None))

    def test_a_ghost_touching_pacman_still_costs_a_life(self):
        # Collision stayed per-frame in pixels. Park Blinky on top of Pac-Man.
        def teleport_ghost(k, ns):
            if k == 10:
                ns["game"].ghosts[0].x, ns["game"].ghosts[0].y = ns["game"].player.x, ns["game"].player.y
        t = play(20, presses={8: [UP]}, on_frame=teleport_ghost)
        self.assertEqual(t[10]["lives"], 3)
        self.assertEqual(t[11]["lives"], 2)
        # ...and he respawns centred, facing right, with no leftover queued turn.
        self.assertEqual((t[11]["x"], t[11]["y"], t[11]["dir"], t[11]["queued"]),
                         (364, 552, RIGHT, None))

    def test_a_turn_queued_before_a_death_does_not_come_back_after_the_respawn(self):
        # UP is pressed at k=0 (blocked at the spawn tile, so queued) and left
        # held. Blinky kills him at k=10, before column 15. The respawn drops
        # the queue and nothing re-queues it: a key held through a death must
        # be pressed again.
        def teleport_ghost(k, ns):
            if k == 10:
                ns["game"].ghosts[0].x, ns["game"].ghosts[0].y = ns["game"].player.x, ns["game"].player.y
        t = play(90, presses={0: [UP]}, on_frame=teleport_ghost)
        self.assertEqual(t[11]["lives"], 2)
        self.assertEqual(t[11]["queued"], None)
        for k in range(11, 90):
            self.assertEqual((t[k]["dir"], t[k]["y"]), (RIGHT, 552), f"frame {k}")

    def test_a_ghost_cannot_be_walked_through_head_on(self):
        # Drive Blinky leftwards along Pac-Man's corridor (2 px/frame) while he
        # runs right (2 px/frame): they close at 4 px/frame. They must register
        # a hit while still overlapping, instead of swapping places unnoticed.
        ghost_x = {}

        def ghost_charges(k, ns):
            ghost_x[k] = 364 + 26 * 8 - 2 * k
            ns["game"].ghosts[0].x, ns["game"].ghosts[0].y = ghost_x[k], 552

        t = play(70, on_frame=ghost_charges)
        hit = next(k for k, s in enumerate(t) if s["lives"] < 3)
        gap = abs(ghost_x[hit - 1] - t[hit - 1]["x"])
        self.assertLessEqual(gap, 30, f"hit registered with the ghost {gap}px away")
        self.assertGreater(hit, 20, "collided far too early")

    def test_an_eaten_ghost_returns_to_the_cage_revives_and_roams_on_the_tile_grid(self):
        # Bug: a revived ghost was moved once more at the dead speed (3 px),
        # which left its y off the tile grid (309, then 307, 305, ... never a
        # multiple of 24). The ghost only picks a new direction when it is
        # exactly on a tile, so it never did: it ran straight until a wall and
        # then shuttled back and forth towards its target. Check all four.
        for g in GHOSTS:
            with self.subTest(ghost=g):
                def eat_it(k, ns):
                    if k == 5:                    # power pellet, ghost right on top of Pac-Man
                        ns["game"].power, ns["game"].ghostspeed = True, 1
                        ns["game"].ghosts[GHOSTS.index(g)].box = False
                        ns["game"].ghosts[GHOSTS.index(g)].x, ns["game"].ghosts[GHOSTS.index(g)].y = ns["game"].player.x, ns["game"].player.y
                    if k > 5:
                        ns["game"].powertimer = 0      # keep the power on
                        for o in GHOSTS:          # park the others in the cage
                            if o != g:
                                og = ns["game"].ghosts[GHOSTS.index(o)]
                                og.x, og.y = 338, 312
                                og.dead, og.box = False, False
                t = play(800, on_frame=eat_it)
                gh = [s["ghosts"][g] for s in t]              # (x, y, dead, box, direction)
                self.assertTrue(gh[6][2], "eaten")
                rev = next(k for k in range(7, len(gh)) if gh[k - 1][2] and not gh[k][2])
                self.assertEqual(t[rev]["lives"], 3)
                self.assertEqual((gh[rev][0], gh[rev][1]), (338, 310))      # revived: one 2 px step, on the grid
                for i in range(1, 8):                                       # normal speed leaving the cage
                    self.assertEqual(gh[rev + i][1], gh[rev][1] - 2 * i)
                self.assertLess(gh[rev + 40][1], 288, "left the cage")
                end = next((k for k in range(rev, len(t)) if t[k]["lives"] < 3), len(t))
                aligned = [k for k in range(rev, end)
                           if gh[k][1] % 24 == 0 and gh[k][0] % 26 <= 1]    # exactly on a tile: can choose a turn
                self.assertGreater(len(aligned), 10, "never back on the tile grid")

    def test_the_loop_ends_at_game_over_after_the_third_death(self):
        # Without the exit the loop would run to the 2000-frame cap below (the harness stops it
        # there); a real exit makes the trace shorter and leaves game_over set.
        seen = {}

        def keep_killing(k, ns):
            seen["game"] = ns["game"]
            g = ns["game"]
            if k >= 10 and k % 5 == 0:       # Blinky on top of him; each death respawns him
                g.ghosts[0].x, g.ghosts[0].y = g.player.x, g.player.y
        t = play(2000, on_frame=keep_killing)
        self.assertLess(len(t), 2001)
        self.assertTrue(seen["game"].game_over)
        self.assertEqual(seen["game"].lives, 0)
        self.assertFalse(seen["game"].won)

    def test_the_loop_ends_as_a_win_when_the_last_pellet_is_eaten(self):
        seen = {}

        def leave_one_pellet(k, ns):
            seen["game"] = ns["game"]
            g = ns["game"]
            if k == 0:                       # only the pellet just ahead of Pac-Man (row 23, col 15)
                for r, row in enumerate(g.level):
                    for c, tile in enumerate(row):
                        if tile in (7, 8) and (r, c) != (23, 15):
                            row[c] = 0
                g.pellets_left = 1
        t = play(2000, on_frame=leave_one_pellet)
        self.assertLess(len(t), 100)
        self.assertTrue(seen["game"].won)
        self.assertFalse(seen["game"].game_over)
        self.assertEqual(seen["game"].lives, 3)
        self.assertEqual(seen["game"].score, 10)

    def test_long_random_play_survives_deaths_and_respawns(self):
        # 6000 frames of random key presses/releases with the real ghosts
        # hunting him. Exercises dying, respawning and every movement rule
        # together; any exception in the game would fail the test.
        rng = random.Random(7)
        presses, releases = {}, {}
        for k in range(6000):
            if rng.random() < 0.10:
                presses.setdefault(k, []).append(rng.randrange(4))
            if rng.random() < 0.08:
                releases.setdefault(k, []).append(rng.randrange(4))
        t = play(6000, presses=presses, releases=releases)
        self.assertGreater(len(t), 100)
        for k, s in enumerate(t):
            self.assertEqual((s["x"] % 2, s["y"] % 2), (0, 0), f"frame {k}")
            self.assertIn(s["dir"], (0, 1, 2, 3))
        died = [k for k in range(1, len(t)) if t[k]["lives"] < t[k - 1]["lives"]]
        for k in died:                          # every death respawns him centred, facing right, nothing queued
            self.assertEqual((t[k]["x"], t[k]["y"], t[k]["dir"], t[k]["queued"]), (364, 552, RIGHT, None))
        print(f"  [{len(t)} frames played, {len(died)} deaths, final score {t[-1]['score']}]")


class DebugOverlayDoesNotAffectPlay(unittest.TestCase):
    F3 = pygame.K_F3

    def test_overlay_is_off_by_default_and_f3_toggles_it(self):
        off, on, twice = {}, {}, {}
        play(30, stats=off)
        play(30, raw_keys={0: [self.F3]}, stats=on)
        play(30, raw_keys={0: [self.F3], 10: [self.F3]}, stats=twice)
        self.assertEqual(off["overlay_draws"], 0)
        self.assertGreater(on["overlay_draws"], 25)        # drawn on (nearly) every frame
        self.assertTrue(0 < twice["overlay_draws"] < 15)   # toggled off again at k=10

    def test_f3_changes_nothing_in_a_scripted_run_with_turns(self):
        presses = {3: [UP], 40: [LEFT], 70: [DOWN], 90: [RIGHT]}
        releases = {5: [UP], 45: [LEFT], 75: [DOWN]}
        plain = play(200, presses=presses, releases=releases)
        with_overlay = play(200, presses=presses, releases=releases, raw_keys={0: [self.F3]})
        self.assertEqual(plain, with_overlay)
        self.assertGreater(len({(s["x"], s["y"]) for s in plain}), 50)   # it really moved around

    def test_f3_changes_nothing_in_long_random_play(self):
        rng = random.Random(7)
        presses, releases = {}, {}
        for k in range(6000):
            if rng.random() < 0.10:
                presses.setdefault(k, []).append(rng.randrange(4))
            if rng.random() < 0.08:
                releases.setdefault(k, []).append(rng.randrange(4))
        plain = play(6000, presses=presses, releases=releases)
        stats = {}
        with_overlay = play(6000, presses=presses, releases=releases,
                            raw_keys={0: [self.F3]}, stats=stats)
        self.assertEqual(plain, with_overlay)
        self.assertGreater(stats["overlay_draws"], 900)   # game over after 3 deaths, ~980 frames
        self.assertTrue(any(plain[k]["lives"] < plain[k - 1]["lives"] for k in range(1, len(plain))))

    def test_overlay_really_paints_pixels_when_on(self):
        # Pixel check on the real screen: the true tile (col 14, row 23) is
        # tinted when the overlay is on, and untouched when it is off.
        def pixel(raw_keys):
            seen = {}
            def grab(k, ns):
                if k == 5:
                    seen["p"] = tuple(ns["screen"].get_at((14 * 26 + 2, 23 * 24 + 2)))[:3]
            play(6, raw_keys=raw_keys, on_frame=grab)
            return seen["p"]
        # on_frame at k=5 runs before frame 5 is drawn, so it sees frame 4's pixels
        self.assertNotEqual(pixel({0: [self.F3]}), pixel({}))


class DebugViewKeys(unittest.TestCase):
    """The 1/2/3 view keys: only while debug is on, only their own view, and never gameplay."""
    F3, K1, K2, K3 = pygame.K_F3, pygame.K_1, pygame.K_2, pygame.K_3
    DEFAULTS = {"player": True, "ghosts": True, "hitboxes": False}

    @staticmethod
    def views_at(frames, raw_keys):
        """{k: copy of debug_views as seen at trace[k]} plus {k: debug_on}."""
        views, on = {}, {}

        def grab(k, ns):
            views[k] = dict(ns["debug_views"])
            on[k] = ns["debug_on"]
        play(frames, raw_keys=raw_keys, on_frame=grab)
        return views, on

    def test_number_keys_do_nothing_while_debug_is_off(self):
        stats = {}
        views = {}
        play(10, raw_keys={0: [self.K1, self.K2, self.K3], 3: [self.K1]}, stats=stats,
             on_frame=lambda k, ns: views.update({k: dict(ns["debug_views"])}))
        self.assertEqual(views[9], self.DEFAULTS)
        self.assertEqual(stats["overlay_draws"], 0)

    def test_with_debug_on_each_key_flips_exactly_its_own_view(self):
        keys = {0: [self.F3], 2: [self.K1], 4: [self.K2], 6: [self.K3], 8: [self.K3], 10: [self.K1]}
        views, on = self.views_at(14, keys)
        self.assertTrue(on[1])
        self.assertEqual(views[1], self.DEFAULTS)
        self.assertEqual(views[3], {"player": False, "ghosts": True, "hitboxes": False})
        self.assertEqual(views[5], {"player": False, "ghosts": False, "hitboxes": False})
        self.assertEqual(views[7], {"player": False, "ghosts": False, "hitboxes": True})
        self.assertEqual(views[9], {"player": False, "ghosts": False, "hitboxes": False})
        self.assertEqual(views[11], {"player": True, "ghosts": False, "hitboxes": False})

    def test_view_state_survives_f3_off_and_on_and_keys_are_ignored_while_off(self):
        keys = {0: [self.F3], 2: [self.K2], 4: [self.F3], 6: [self.K1, self.K3], 8: [self.F3]}
        views, on = self.views_at(12, keys)
        self.assertEqual((on[3], on[5], on[9]), (True, False, True))
        self.assertEqual(views[3], {"player": True, "ghosts": False, "hitboxes": False})
        self.assertEqual(views[9], {"player": True, "ghosts": False, "hitboxes": False})   # keys at 6 ignored

    def test_hitbox_view_paints_red_dots_at_the_ghost_corners(self):
        corners = [(0, 0), (26, 24), (26, 0), (0, 24)]

        def dots(raw_keys):
            seen = {}

            def grab(k, ns):
                if k == 5:    # the screen still holds frame 4, drawn from these ghost positions
                    seen["px"] = [tuple(ns["screen"].get_at((gh.x + dx, gh.y + dy)))[:3]
                                  for gh in ns["game"].ghosts for dx, dy in corners]
            play(6, raw_keys=raw_keys, on_frame=grab)
            return seen["px"]
        on, off = dots({0: [self.F3, self.K3]}), dots({0: [self.F3]})
        self.assertEqual(on, [(255, 0, 0)] * 16)
        self.assertNotIn((255, 0, 0), off)
        self.assertNotIn((255, 0, 0), dots({}))

    def test_ghost_labels_are_painted_only_while_the_ghosts_view_is_on(self):
        def region(raw_keys):
            seen = {}

            def grab(k, ns):
                if k == 5:
                    x, y = ns["game"].ghosts[0].x, ns["game"].ghosts[0].y
                    text = debug_overlay.ghost_text("Blinky", x, y, ns["game"].ghosts[0].direction)
                    w, h = pygame.font.Font("freesansbold.ttf", debug_overlay.TEXT_SIZE).size(text)
                    lx, ly = debug_overlay.label_pos(x, y, w, h, True)
                    seen["px"] = [tuple(ns["screen"].get_at((i, j)))[:3]
                                  for i in range(lx, lx + w) for j in range(ly, ly + h)]
            play(6, raw_keys=raw_keys, on_frame=grab)
            return seen["px"]
        on = region({0: [self.F3]})
        off = region({0: [self.F3, self.K2]})
        self.assertGreater(on.count((255, 255, 255)), off.count((255, 255, 255)) + 20)

    def test_no_view_combination_changes_gameplay_in_a_scripted_run(self):
        presses = {3: [UP], 40: [LEFT], 70: [DOWN], 90: [RIGHT]}
        releases = {5: [UP], 45: [LEFT], 75: [DOWN]}
        plain = play(200, presses=presses, releases=releases)
        for player in (False, True):
            for ghosts in (False, True):
                for hitboxes in (False, True):
                    # views start at player ON, ghosts ON, hitboxes OFF: press a key to flip each one that differs
                    flips = [k for k, want in ((self.K1, player), (self.K2, ghosts), (self.K3, hitboxes))
                             if want != self.DEFAULTS[debug_overlay.VIEW_KEYS[k]]]
                    stats = {}
                    t = play(200, presses=presses, releases=releases,
                             raw_keys={0: [self.F3], 1: flips}, stats=stats)
                    self.assertEqual(plain, t, (player, ghosts, hitboxes))
                    self.assertGreater(stats["overlay_draws"], 190)

    def test_mashing_f3_and_number_keys_changes_nothing_in_long_random_play(self):
        rng = random.Random(11)
        presses, releases, raw = {}, {}, {}
        for k in range(6000):
            if rng.random() < 0.10:
                presses.setdefault(k, []).append(rng.randrange(4))
            if rng.random() < 0.08:
                releases.setdefault(k, []).append(rng.randrange(4))
            if rng.random() < 0.05:
                raw.setdefault(k, []).append(rng.choice([self.F3, self.K1, self.K2, self.K3]))
        plain = play(6000, presses=presses, releases=releases)
        stats = {}
        mashed = play(6000, presses=presses, releases=releases, raw_keys=raw, stats=stats)
        self.assertEqual(plain, mashed)
        self.assertGreater(stats["overlay_draws"], 100)
        self.assertTrue(any(plain[k]["lives"] < plain[k - 1]["lives"] for k in range(1, len(plain))))
        # also with everything switched on from the start
        stats = {}
        everything = play(6000, presses=presses, releases=releases,
                          raw_keys={0: [self.F3], 1: [self.K3]}, stats=stats)
        self.assertEqual(plain, everything)
        self.assertGreater(stats["overlay_draws"], 900)


if __name__ == "__main__":
    unittest.main(verbosity=2)
