"""Ghost state and movement logic, with no drawing and no pygame.

This used to live in pacmanGame.py, which starts its game loop the moment it is
imported, so none of it could be tested. Here it is plain data + logic: import it,
build a Ghost, call its methods, check the numbers.

Drawing a ghost (which sprite to use) stays in pacmanGame.py: it needs the screen
and the images, and this module must not.

This is a straight move of the old code: every quirk (the order of `random` calls,
the ghosts being re-created each frame, ...) is kept on purpose, because the golden
traces (test_golden_trace.py) compare the game against a recording of it.
"""
import collections
import random

from tiles import SCREEN_W, COLS, ROWS, TILE_W, TILE_H, aligned_pixel

# Tiles a ghost may walk on. Same list as `valid_path` in pacmanGame.py.
VALID_PATH = [0, 7, 8, '*']

# Where each ghost starts and restarts: (x, y, direction), indexed by ghost id.
SPAWNS = [(338, 264, 0), (338, 312, 2), (364, 312, 2), (364, 336, 2)]

# Pixel position past which a ghost wraps to the other side of the screen.
WRAP_X = SCREEN_W - 75

# Direction codes: 0 right, 1 left, 2 up, 3 down.


def make_ghosts(board, rng=None, num_ghosts=4):
    """The first `num_ghosts` (0..4) ghosts at their spawns, in id order: blinky, pinky, inky, clyde.

    Ghosts never read each other, so leaving some out changes nothing for the rest (except
    that the shared rng is then consumed less).

    All four share the one `rng` (a random.Random), as they used to share the global stream.
    """
    rng = rng if rng is not None else random.Random()
    return [Ghost(x, y, 2, False, id, direction, False, board, rng)
            for id, (x, y, direction) in enumerate(SPAWNS[:num_ghosts])]


def overlaps(ghost, center_x, center_y):
    """True if the ghost touches Pac-Man (centre at center_x, center_y): both centres within 15 px.

    Uses the ghost's centre as of the start of the frame (see Ghost.refresh).
    """
    return (center_x-15 <= ghost.centerx <= center_x+15) and (center_y-15 <= ghost.centery <= center_y+15)


def bfs(grid, start, end):
    """Shortest path of (col, row) tiles from start to end, or None if unreachable.

    Breadth-first search. The ghost gate (9) counts as walkable here.
    """
    queue = collections.deque([[start]])
    seen = set([start])
    while queue:
        path = queue.popleft()
        x, y = path[-1]
        if x == end[0] and y == end[1]:
            return path
        for x2, y2 in ((x+1, y), (x-1, y), (x, y+1), (x, y-1)):
            if 0 <= x2 < COLS and 0 <= y2 < ROWS and grid[y2][x2] in [0, 7, 8, 9, '*'] and (x2, y2) not in seen:
                queue.append(path + [(x2, y2)])
                seen.add((x2, y2))


class Ghost:
    """One ghost. `id` is 0 Blinky, 1 Pinky, 2 Inky, 3 Clyde.

    `board` is the maze (board[row][col]). It is passed in, not imported, so the
    ghost always sees the same maze object the game is mutating.
    """

    def __init__(self, ghostx, ghosty, speed, dead, id, direction, box, board, rng=None):
        self.board = board
        self.rng = rng if rng is not None else random.Random()
        self.x = ghostx
        self.y = ghosty
        self.speed = speed
        self.dead = dead
        self.id = id
        self.box = box
        self.direction = direction
        # Corridor drills only (set by game.py); None, the default, is normal behaviour. While
        # set to a (col, row) tile, the ghost keeps the way it faces, with no turns, until it
        # stands exactly on that tile. The tile must be straight ahead with no wall in between.
        self.hold_tile = None
        self.refresh()

    def refresh(self):
        """Recompute what depends on the position: centre, cage flag, open turns.

        The game calls this at the start of every frame (the ghosts used to be
        re-created each frame, which did exactly this). The centre is taken
        BEFORE check_collisions wraps x, and is not updated while the ghost
        moves: both are old quirks the golden traces depend on.
        """
        self.centerx = self.x+12
        self.centery = self.y+11
        self.spawn = self.check_spawn()
        self.turns = self.check_collisions()

    def reset(self):
        """Back to this ghost's spawn (after Pac-Man loses a life): alive, in the cage, speed 2."""
        self.x, self.y, self.direction = SPAWNS[self.id]
        self.dead = False
        self.box = False
        self.speed = 2
        self.hold_tile = None

    def check_collisions(self):
        """Which of the four directions are open from here: [right, left, up, down]."""
        if self.x < 0:
            self.x = WRAP_X
        if self.x > WRAP_X:
            self.x = 0
        self.turns = [False, False, False, False]
        level = self.board
        up_path = level[((self.y+23)//TILE_H)-1][(self.centerx//TILE_W)]
        down_path = level[(self.y//TILE_H)+1][(self.centerx//TILE_W)]
        right_path = level[(self.centery//TILE_H)][(self.x//TILE_W)+1]
        left_path = level[(self.centery//TILE_H)][((self.x+24)//TILE_W)-1]
        if left_path in VALID_PATH:
            self.turns[1] = True
        if right_path in VALID_PATH:
            self.turns[0] = True
        if up_path in VALID_PATH or up_path == 9:
            self.turns[2] = True
        if down_path in VALID_PATH or (down_path == 9 and self.dead):
            self.turns[3] = True
        return self.turns

    def check_spawn(self):
        """True while the ghost is inside the cage area."""
        if 330 < self.x < 370 and 310 < self.y < 340:
            return True
        return False

    def _steer_along(self, path):
        """Face the way the first step of a BFS path goes."""
        if path[1][0] > path[0][0]:
            self.direction = 0
        if path[1][0] < path[0][0]:
            self.direction = 1
        if path[1][1] < path[0][1]:
            self.direction = 2
        if path[1][1] > path[0][1]:
            self.direction = 3

    def _random_turn(self):
        """Wandering: when exactly on a tile, pick a random open direction (never a U-turn).

        Used by every ghost whenever it can keep going the way it faces. The
        `rng.sample` call must stay exactly as it is: the golden traces
        depend on the sequence of random numbers it consumes.
        """
        if self.y//TILE_H == (self.y+23)//TILE_H and self.x//TILE_W == (self.x+24)//TILE_W:
            valid_directions = [index for index, value in enumerate(self.turns) if value]
            if self.direction == 0:
                if 1 in valid_directions:
                    valid_directions.remove(1)
            if self.direction == 1:
                if 0 in valid_directions:
                    valid_directions.remove(0)
            if self.direction == 2:
                if 3 in valid_directions:
                    valid_directions.remove(3)
            if self.direction == 3:
                if 2 in valid_directions:
                    valid_directions.remove(2)
            randDirection = self.rng.sample(valid_directions, 1)
            self.direction = randDirection[0]

    def move_blinky(self, center_x, center_y):
        """Blinky heads straight for Pac-Man."""
        if self.spawn:
            self.direction = 2
            return self.direction
        if not(self.turns[self.direction]):
            path = bfs(self.board, (self.centerx//TILE_W, self.centery//TILE_H), (center_x//TILE_W, center_y//TILE_H))
            if len(path) > 1:
                self._steer_along(path)
        else:
            self._random_turn()
        return self.direction

    def move_pinky(self, center_x, center_y, player_direction):
        """Pinky aims up to 4 tiles ahead of Pac-Man."""
        if self.spawn:
            self.direction = 2
            return self.direction
        validTarget = False
        buffer = 4
        if not(self.turns[self.direction]):
            while not(validTarget):
                if player_direction == 0:
                    targetx = center_x//TILE_W + buffer
                    targety = center_y//TILE_H
                if player_direction == 1:
                    targetx = center_x//TILE_W - buffer
                    targety = center_y//TILE_H
                if player_direction == 2:
                    targetx = center_x//TILE_W
                    targety = center_y//TILE_H - buffer
                if player_direction == 3:
                    targetx = center_x//TILE_W
                    targety = center_y//TILE_H + buffer
                if 0 <= targetx < COLS and 0 <= targety < ROWS and self.board[targety][targetx] in [0, 7, 8, 9, '*']:
                    validTarget = True
                else:
                    buffer -= 1
            path = bfs(self.board, (self.centerx//TILE_W, self.centery//TILE_H), (targetx, targety))
            if len(path) > 1:
                self._steer_along(path)
        else:
            self._random_turn()
        return self.direction

    def move_inky(self, center_x, center_y):
        """Inky aims at the point mirrored through Pac-Man (twice the vector to him)."""
        if self.spawn:
            self.direction = 2
            return self.direction
        boards = self.board
        if not self.turns[self.direction]:
            x_vector = 2*(center_x-self.centerx)
            y_vector = 2*(center_y-self.centery)
            target_x = (x_vector+self.centerx)//TILE_W
            target_y = (y_vector+self.centery)//TILE_H
            if target_x >= 27:
                target_x = 26
            if target_x <= 0:
                target_x = 1
            if target_y >= 30:
                target_y = 29
            if target_y <= 0:
                target_y = 1
            tempCounter = 1
            while boards[target_y][target_x] not in [0, 7, 8, '*']:
                if 0 < tempCounter+target_y < 31:
                    if boards[target_y+tempCounter][target_x] in [0, 7, 8, '*']:
                        target_y += tempCounter
                if 0 < tempCounter-target_y < 31:
                    if boards[target_y-tempCounter][target_x] in [0, 7, 8, '*']:
                        target_y -= tempCounter
                if 0 < tempCounter+target_x < 28:
                    if boards[target_y][target_x+tempCounter] in [0, 7, 8, '*']:
                        target_x += tempCounter
                if 0 < tempCounter+target_x < 28:
                    if boards[target_y][target_x-tempCounter] in [0, 7, 8, '*']:
                        target_x -= tempCounter
                tempCounter += 1
            # Oddity kept from the original: if bfs finds no path it returns None,
            # len(None) raises TypeError, and the game prints and freezes for 30 s.
            try:
                path = bfs(boards, (self.centerx//TILE_W, self.centery//TILE_H), (target_x, target_y))
                if len(path) > 1:
                    self._steer_along(path)
            except TypeError:
                # bfs found no path (returns None). This was a debugging pause (print + sleep 30 s)
                # while Inky's targeting was built; it would freeze a training worker, so the ghost
                # now just keeps its current direction for this frame.
                pass
        else:
            self._random_turn()
        return self.direction

    def move_clyde(self, center_x, center_y):
        """Clyde chases when Pac-Man is 8+ tiles away, otherwise runs to the bottom-left corner."""
        if self.spawn:
            self.direction = 2
            return self.direction
        if not(self.turns[self.direction]):
            path = bfs(self.board, (self.centerx//TILE_W, self.centery//TILE_H), (center_x//TILE_W, center_y//TILE_H))
            if len(path) >= 9:
                self._steer_along(path)
            else:
                path = bfs(self.board, (self.centerx//TILE_W, self.centery//TILE_H), (1, 29))
                if len(path) > 1:
                    self._steer_along(path)
        else:
            self._random_turn()
        return self.direction

    def dead_move(self):
        """An eaten ghost heads back to the cage; on arrival it revives."""
        if 340 < self.x < 365 and 286 < self.y < 290:
            return 3
        elif self.x//TILE_W == 338//TILE_W and self.y//TILE_H == 312//TILE_H:
            self.dead = False
            self.direction = 2
            self.y = 312
            self.x = 338
            self.box = True
            # Revive at the normal speed: the main loop still moves this ghost
            # once this frame, and a 3 px step would knock y off the tile grid
            # (see the test for why that breaks the ghost for good).
            self.speed = 2
            return 2
        else:
            path = bfs(self.board, (self.centerx//TILE_W, self.centery//TILE_H), (338//TILE_W, 312//TILE_H))
            if len(path) > 1:
                if self.y-5 <= (self.y//TILE_H)*TILE_H <= self.y+5:
                    if path[1][0] > path[0][0]:
                        self.direction = 0
                    if path[1][0] < path[0][0]:
                        self.direction = 1
                if self.x-5 <= (self.x//TILE_W)*TILE_W <= self.x+5:
                    if path[1][1] < path[0][1]:
                        self.direction = 2
                    if path[1][1] > path[0][1]:
                        self.direction = 3
        return self.direction

    def update(self, center_x, center_y, player_direction):
        """One frame of movement. Returns the direction chosen (the game saves it).

        `center_x, center_y` is Pac-Man's centre, `player_direction` his direction.
        Order matters and is the old main-loop order: fix the speed, choose a
        direction (dead ghosts go home, others use their own AI), then move
        `speed` pixels if that direction is open. A ghost holding its line
        (see hold_tile) makes no choice, and so draws no random numbers.
        """
        # Let go for good on arrival (the normal AI chooses from this very frame), or if eaten.
        if self.hold_tile is not None and (
                self.dead or (self.x, self.y) == aligned_pixel(*self.hold_tile)):
            self.hold_tile = None
        if self.box:
            self.speed = 2
        if self.dead:
            self.speed = 3
            direction = self.dead_move()
        elif self.hold_tile is not None:
            direction = self.direction
        elif self.id == 0:
            direction = self.move_blinky(center_x, center_y)
        elif self.id == 1:
            direction = self.move_pinky(center_x, center_y, player_direction)
        elif self.id == 2:
            direction = self.move_inky(center_x, center_y)
        else:
            direction = self.move_clyde(center_x, center_y)
        # `turns` was worked out when the ghost was created this frame and is not
        # refreshed by dead_move/revive: kept as it was.
        if direction == 0 and self.turns[0]:
            self.x += self.speed
        if direction == 1 and self.turns[1]:
            self.x -= self.speed
        if direction == 2 and self.turns[2]:
            self.y -= self.speed
        if direction == 3 and self.turns[3]:
            self.y += self.speed
        return direction
