from board import boards
import pygame
import math

# Turning rules live in movement.py / tiles.py so they can be unit-tested
# (this file starts the game loop on import, so nothing here can be).
from movement import press, step
from tiles import RIGHT, LEFT, UP, DOWN
import debug_overlay
from ghosts import VALID_PATH, make_ghosts, overlaps
from player import Player

pygame.init()

width=758
height=800

tile_height = (height-50)//31
tile_width = (width-30)//28

initBoard = boards.copy()

screen=pygame.display.set_mode([width,height])
timer=pygame.time.Clock()
fps=60
font = pygame.font.Font('freesansbold.ttf', 20)
level = boards
power=False
powertimer=0
player_images = []
for i in range(1,3):
    player_images.append(pygame.transform.scale(pygame.image.load(f"pacman-v3/assets/player_images/{i}.png"),(25,23)))
ghost_images = []
for i in range(1,7):
    ghost_images.append(pygame.transform.scale(pygame.image.load(f'pacman-v3/assets/ghost_images/{i}.png'),(25,23)))
counter=0

# Pac-Man's state (x, y, direction, queued_turn) lives in player.py. He starts exactly
# centred in tile column 14 / row 23 (it used to be x=355, 9 px short of centre). Being
# centred on the grid is what lets him land on every tile centre later, which is where
# turns are performed.
player = Player()
# Debug overlay (debug_overlay.py), toggled with F3. Off by default.
debug_on = False
# Which debug views are shown while it is on; keys 1/2/3 flip them (debug_overlay.VIEW_KEYS).
debug_views = dict(debug_overlay.DEFAULT_VIEWS)

# arrow key -> direction code (0 right, 1 left, 2 up, 3 down)
KEY_TO_DIRECTION = {
    pygame.K_RIGHT: RIGHT,
    pygame.K_LEFT: LEFT,
    pygame.K_UP: UP,
    pygame.K_DOWN: DOWN,
}

lives = 3
livesBuffer = 0
score = 0
numGhostsEaten = 0
pelletsEaten = 0

#Ghost Data: the four ghosts (blinky, pinky, inky, clyde) live on, with their state, in this list.
ghostspeed=2
ghosts = make_ghosts(level)
GHOST_NAMES = ("Blinky", "Pinky", "Inky", "Clyde")

targets = [(player.x,player.y),(player.x,player.y),(player.x,player.y),(player.x,player.y)]

#environment functions
def get_player_pos():
    return [player.x,player.y]

def draw_ghost(ghost, power):
    # Which sprite: eaten ghosts are eyes (5), frightened ones blue (4) unless they have
    # just left the cage (box), otherwise the ghost's own sprite (0-3 by id).
    if ghost.dead:
        screen.blit(ghost_images[5],(ghost.x,ghost.y))
    elif power and not(ghost.box):
        screen.blit(ghost_images[4],(ghost.x,ghost.y))
    else:
        screen.blit(ghost_images[ghost.id],(ghost.x,ghost.y))

def draw_board(lvl):
    tile_height = (height-50)//31
    tile_width = (width-30)//28
    for i in range(len(lvl)):
        for j in range(len(lvl[i])):
            if level[i][j] == 7:
                pygame.draw.circle(screen, 'orange', ((j*tile_width)+ .5*tile_width, i*tile_height + .5*tile_height),4)
            if level[i][j] == 8:
                pygame.draw.circle(screen, 'orange', ((j*tile_width)+ .5*tile_width, i*tile_height + .5*tile_height),10)
            if level[i][j] ==1:
                pygame.draw.line(screen, 'blue',(j*tile_width,i*tile_height+.5*tile_height),(j*tile_width+tile_width,i*tile_height+.5*tile_height),4)
            if level[i][j] ==2:
                pygame.draw.line(screen, 'blue',(j*tile_width+.5*tile_width,i*tile_height),(j*tile_width+.5*tile_width,i*tile_height+tile_height),4)
            if level[i][j] == 4:
                pygame.draw.arc(screen,'blue',[(j*tile_width) - .5*tile_width+2, i*tile_height + .5*tile_height,tile_width,tile_height], 0,math.pi/2,4)
            if level[i][j] == 3:
                pygame.draw.arc(screen,'blue',[(j*tile_width) + .5*tile_width-1, i*tile_height + .5*tile_height,tile_width,tile_height], math.pi/2,math.pi,4)
            if level[i][j] == 5:
                pygame.draw.arc(screen,'blue',[(j*tile_width) + .5*tile_width-1, i*tile_height - .5*tile_height+2,tile_width,tile_height], math.pi,1.5*math.pi,4)
            if level[i][j] == 6:
                pygame.draw.arc(screen,'blue',[(j*tile_width) - .5*tile_width+1, i*tile_height - .5*tile_height+1,tile_width,tile_height], math.pi*1.5,2*math.pi,4)
            if level[i][j] == 9:
                pygame.draw.line(screen, 'pink',(j*tile_width,i*tile_height+.5*tile_height),(j*tile_width+tile_width,i*tile_height+.5*tile_height),4)


def draw_score(score):
    text = font.render(f'Score: {score}', True,'white')
    screen.blit(text, [10,760])

def draw_player():
    if player.direction == 0:
        screen.blit(player_images[counter//5], (player.x,player.y))
    elif player.direction == 1:
        screen.blit(pygame.transform.flip(player_images[counter//5],True,False), (player.x,player.y))
    elif player.direction == 2:
        screen.blit(pygame.transform.rotate(player_images[counter//5],90), (player.x,player.y))
    elif player.direction == 3:
        screen.blit(pygame.transform.rotate(player_images[counter//5],270), (player.x,player.y))

def pelletScore(centerx,centery):
    scor=0
    tile_height = (height-50)//31
    tile_width = (width-30)//28
    currTile = level[centery//tile_height][(centerx//tile_width)]
    if currTile == 7:
        level[centery//tile_height][(centerx//tile_width)] = 0
        scor +=10
    if currTile == 8:
        level[centery//tile_height][(centerx//tile_width)] = 0
        scor +=50
    return scor

def lifeLost():
    # Back to the start: Pac-Man and all four ghosts (each ghost's spawn is in ghosts.py).
    # The caller also sets power False and ghostspeed 2 (they are globals of this script).
    player.reset()      # also drops a queued turn: it must not survive the respawn
    for ghost in ghosts:
        ghost.reset()

run=True
while run:
    timer.tick(fps)
    if counter < 9:
        counter+=1
    else:
        counter=0
            


    screen.fill('black')
    draw_board(level)
    draw_player()
    draw_score(score)
    tempScore=0
    center_x=math.floor(player.x + .5*(width-30)//28)
    center_y=math.floor(player.y + .5*(height-50)//31)
    # The ghosts persist between frames, but each frame starts by refreshing what the old
    # code recomputed when it re-created them: speed (the global), centre, cage flag, open turns.
    for ghost in ghosts:
        ghost.speed = ghostspeed
        ghost.refresh()
    # Drawn here (as the old Ghost.__init__ did): at their start-of-frame position and with
    # the power flag as it was before this frame's pellet.
    for ghost in ghosts:
        draw_ghost(ghost, power)
    # Move each ghost in turn (order matters: they share the random number stream).
    # The returned direction is kept (dead_move can return one without setting it).
    for ghost in ghosts:
        ghost.direction = ghost.update(center_x, center_y, player.direction)
    if player.x < 0:
        player.x = width-75
    if player.x >width-75:
        player.x = 0
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            run=False
        if event.type == pygame.KEYDOWN:
            # An arrow key press either changes direction now (reverse),
            # queues a turn for the next junction, or cancels a queued turn.
            # The rules are in movement.press.
            if event.key in KEY_TO_DIRECTION:
                player.direction, player.queued_turn = press(player.x, player.y, player.direction, player.queued_turn,
                                                             KEY_TO_DIRECTION[event.key], level, VALID_PATH)
            if event.key == pygame.K_F3:
                # One toggle per press (KEYDOWN, not polling). F3 is not an
                # arrow key, so it never reaches press().
                debug_on = not debug_on
            if debug_on and event.key in debug_overlay.VIEW_KEYS:
                # Only while debug is on; not an arrow key, so it never reaches press().
                view = debug_overlay.VIEW_KEYS[event.key]
                debug_views[view] = not debug_views[view]

    # Move 2 px (glides as before). A queued turn is taken only when he is
    # centred in a tile; if a wall is dead ahead he waits there. See movement.step.
    player.x, player.y, player.direction, player.queued_turn, moved = step(
        player.x, player.y, player.direction, player.queued_turn, level, VALID_PATH)
    if moved:
        tempScore = pelletScore(center_x,center_y)
        score+=tempScore
    if tempScore > 10:
        power=True
        for ghost in ghosts:
            ghost.box=False
        powertimer=0
        numGhostsEaten = 0
        ghostspeed=1
    # Ghost collisions, in blinky, pinky, inky, clyde order. The first lethal one wins.
    died = False
    for ghost in ghosts:
        hit = overlaps(ghost, center_x, center_y)
        if power:
            if not ghost.box:
                if hit:
                    ghost.dead=True      # frightened and out of the cage: eaten
            elif hit:
                died = True              # revived ghosts (box) are dangerous even during power
                break
        elif hit:
            died = True                  # no power: any touch is lethal (dead ghosts included)
            break
    if died:
        lives-=1
        lifeLost()
        # Quirks kept from the old code on purpose (golden traces depend on them):
        # the old code returned `powerTimer` (capital T), a typo for `powertimer`, so
        # powertimer is NOT reset on death; power and ghostspeed are.
        power=False
        ghostspeed=2
        # `continue` skips the rest of the frame: the lives==0 check, the lives
        # drawing and the powertimer tick (game over is noticed one frame later).
        continue
    if lives==0:
        run=False
        continue
    livesx=600
    livesBuffer=0
    for i in range(lives):
        livesx=600+livesBuffer
        screen.blit(player_images[0], (livesx,760))
        livesBuffer+=30
    if 0 < tempScore <=10:
        pelletsEaten+=1
    if powertimer < 950:
        powertimer+=1
    else:
        ghostspeed=2
        power=False
        powertimer=0

    '''pelletsVis=False
    for i in boards:
        if 8 in i:
            pelletsVis=True
            break
    if not pelletsVis:
        boards = initBoard.copy()
        lifeLost()
    '''

    if debug_on:
        debug_overlay.draw(screen, debug_views, (player.x, player.y, player.direction, player.queued_turn),
                           [(name, ghost.x, ghost.y, ghost.direction) for name, ghost in zip(GHOST_NAMES, ghosts)])
    pygame.display.flip()
pygame.quit()