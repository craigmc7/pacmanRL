from board import boards
import pygame
import math
import collections
import random
import time

# Turning rules live in movement.py / tiles.py so they can be unit-tested
# (this file starts the game loop on import, so nothing here can be).
from movement import press, step
from tiles import RIGHT, LEFT, UP, DOWN
import debug_overlay
from ghosts import Ghost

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
direction=0
counter=0

# Pac-Man starts exactly centred in tile column 14 / row 23 (it used to be
# x=355, 9 px short of centre). Being centred on the grid is what lets him
# land on every tile centre later, which is where turns are performed.
player_x = 364
player_y = 552
# A turn the player has asked for and that will be taken at the next tile
# centre (None = nothing queued). See movement.py.
queued_turn = None
# Debug overlay (debug_overlay.py), toggled with F3. Off by default.
debug_on = False
# Which debug views are shown while it is on; keys 1/2/3 flip them (debug_overlay.VIEW_KEYS).
debug_views = dict(debug_overlay.DEFAULT_VIEWS)
valid_path = [0,7,8,'*']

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

#Ghost Data
ghostspeed=2
#blinky
blinky_box=False
blinkydead=False
blinkyx=338
blinkyy=264
blinky_direction=0
#pinky
pinky_box=False
pinkydead=False
pinkyx=338
pinkyy=312
pinky_direction=2
#inky
inky_box=False
inkydead=False
inkyx=364
inkyy=312
inky_direction=2
#clyde
clyde_box=False
clydedead=False
clydex=364
clydey=336
clyde_direction=2

targets = [(player_x,player_y),(player_x,player_y),(player_x,player_y),(player_x,player_y)]

#environment functions
def get_player_pos():
    return [player_x,player_y]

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
    if direction == 0:
        screen.blit(player_images[counter//5], (player_x,player_y))
    elif direction == 1:
        screen.blit(pygame.transform.flip(player_images[counter//5],True,False), (player_x,player_y))
    elif direction == 2:
        screen.blit(pygame.transform.rotate(player_images[counter//5],90), (player_x,player_y))
    elif direction == 3:
        screen.blit(pygame.transform.rotate(player_images[counter//5],270), (player_x,player_y))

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
    global queued_turn
    queued_turn = None      # a turn queued before dying must not survive the respawn
    #Ghost Data
    ghostspeed=2
    #blinky
    blinky_box=False
    blinkydead=False
    blinkyx=338
    blinkyy=264
    blinky_direction=0
    #pinky
    pinky_box=False
    pinkydead=False
    pinkyx=338
    pinkyy=312
    pinky_direction=2
    #inky
    inky_box=False
    inkydead=False
    inkyx=364
    inkyy=312
    inky_direction=2
    #clyde
    clyde_box=False
    clydedead=False
    clydex=364
    clydey=336
    clyde_direction=2
    player_x = 364
    player_y = 552
    direction=0
    return ghostspeed,blinky_box,blinkydead,blinkyx,blinkyy,blinky_direction,pinky_box,pinkyx,pinkydead,pinkyy,pinky_direction,inky_box,inkydead,inkyx,inkyy,inky_direction,clyde_box,clydedead,clydex,clydey,clyde_direction,player_x,player_y,direction,False,0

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
    center_x=math.floor(player_x + .5*(width-30)//28)
    center_y=math.floor(player_y + .5*(height-50)//31)
    blinky = Ghost(blinkyx,blinkyy,ghostspeed,blinkydead,0,blinky_direction,blinky_box,level)
    pinky = Ghost(pinkyx,pinkyy,ghostspeed,pinkydead,1,pinky_direction,pinky_box,level)
    inky = Ghost(inkyx,inkyy,ghostspeed,inkydead,2,inky_direction,inky_box,level)
    clyde = Ghost(clydex,clydey,ghostspeed,clydedead,3,clyde_direction,clyde_box,level)
    ghosts = [blinky, pinky, inky, clyde]
    # Drawn here (as the old Ghost.__init__ did): at their start-of-frame position and with
    # the power flag as it was before this frame's pellet.
    for ghost in ghosts:
        draw_ghost(ghost, power)
    # Move each ghost in turn (order matters: they share the random number stream).
    # The chosen directions are kept in the per-ghost variables the rest of the loop uses.
    blinky_direction, pinky_direction, inky_direction, clyde_direction = [
        ghost.update(center_x, center_y, direction) for ghost in ghosts]
    if player_x < 0:
        player_x = width-75
    if player_x >width-75:
        player_x = 0
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            run=False
        if event.type == pygame.KEYDOWN:
            # An arrow key press either changes direction now (reverse),
            # queues a turn for the next junction, or cancels a queued turn.
            # The rules are in movement.press.
            if event.key in KEY_TO_DIRECTION:
                direction, queued_turn = press(player_x, player_y, direction, queued_turn,
                                               KEY_TO_DIRECTION[event.key], level, valid_path)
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
    player_x, player_y, direction, queued_turn, moved = step(
        player_x, player_y, direction, queued_turn, level, valid_path)
    if moved:
        tempScore = pelletScore(center_x,center_y)
        score+=tempScore
    if tempScore > 10:
        power=True
        blinky.box=False
        pinky.box=False
        inky.box=False
        clyde.box=False
        powertimer=0
        numGhostsEaten = 0
        ghostspeed=1
    if power:
        if not blinky.box:
            if (center_x-15 <=blinky.centerx and center_x+15 >=blinky.centerx) and (center_y-15 <=blinky.centery and center_y+15 >=blinky.centery) and not(blinky.box):
                blinky.dead=True
        else:
            if (center_x-15 <=blinky.centerx and center_x+15 >=blinky.centerx) and (center_y-15 <=blinky.centery and center_y+15 >=blinky.centery):
                lives-=1
                ghostspeed,blinky_box,blinkydead,blinkyx,blinkyy,blinky_direction,pinky_box,pinkyx,pinkydead,pinkyy,pinky_direction,inky_box,inkydead,inkyx,inkyy,inky_direction,clyde_box,clydedead,clydex,clydey,clyde_direction,player_x,player_y,direction,power,powerTimer=lifeLost()
                continue
        if not(pinky.box):
            if (center_x-15 <=pinky.centerx and center_x+15 >=pinky.centerx) and (center_y-15 <=pinky.centery and center_y+15 >=pinky.centery) and not(pinky.box):
                pinky.dead=True
        else:
            if (center_x-15 <=pinky.centerx and center_x+15 >=pinky.centerx) and (center_y-15 <=pinky.centery and center_y+15 >=pinky.centery):
                lives-=1
                ghostspeed,blinky_box,blinkydead,blinkyx,blinkyy,blinky_direction,pinky_box,pinkyx,pinkydead,pinkyy,pinky_direction,inky_box,inkydead,inkyx,inkyy,inky_direction,clyde_box,clydedead,clydex,clydey,clyde_direction,player_x,player_y,direction,power,powerTimer=lifeLost()
                continue
        if not(inky.box):
            if (center_x-15 <=inky.centerx and center_x+15 >=inky.centerx) and (center_y-15 <=inky.centery and center_y+15 >=inky.centery) and not(inky.box):
                inky.dead=True
        else:
            if (center_x-15 <=inky.centerx and center_x+15 >=inky.centerx) and (center_y-15 <=inky.centery and center_y+15 >=inky.centery):
                lives-=1
                ghostspeed,blinky_box,blinkydead,blinkyx,blinkyy,blinky_direction,pinky_box,pinkyx,pinkydead,pinkyy,pinky_direction,inky_box,inkydead,inkyx,inkyy,inky_direction,clyde_box,clydedead,clydex,clydey,clyde_direction,player_x,player_y,direction,power,powerTimer=lifeLost()
                continue
        if not(clyde.box):
            if (center_x-15 <=clyde.centerx and center_x+15 >=clyde.centerx) and (center_y-15 <=clyde.centery and center_y+15 >=clyde.centery) and not(clyde.box):
                clyde.dead=True
        else:
            if (center_x-15 <=clyde.centerx and center_x+15 >=clyde.centerx) and (center_y-15 <=clyde.centery and center_y+15 >=clyde.centery):
                lives-=1
                ghostspeed,blinky_box,blinkydead,blinkyx,blinkyy,blinky_direction,pinky_box,pinkyx,pinkydead,pinkyy,pinky_direction,inky_box,inkydead,inkyx,inkyy,inky_direction,clyde_box,clydedead,clydex,clydey,clyde_direction,player_x,player_y,direction,power,powerTimer=lifeLost()
                continue
    else:
        if (center_x-15 <=blinky.centerx and center_x+15 >=blinky.centerx) and (center_y-15 <=blinky.centery and center_y+15 >=blinky.centery):
            lives-=1
            ghostspeed,blinky_box,blinkydead,blinkyx,blinkyy,blinky_direction,pinky_box,pinkyx,pinkydead,pinkyy,pinky_direction,inky_box,inkydead,inkyx,inkyy,inky_direction,clyde_box,clydedead,clydex,clydey,clyde_direction,player_x,player_y,direction,power,powerTimer=lifeLost()
            continue
        if (center_x-15 <=pinky.centerx and center_x+15 >=pinky.centerx) and (center_y-15 <=pinky.centery and center_y+15 >=pinky.centery):
            lives-=1
            ghostspeed,blinky_box,blinkydead,blinkyx,blinkyy,blinky_direction,pinky_box,pinkyx,pinkydead,pinkyy,pinky_direction,inky_box,inkydead,inkyx,inkyy,inky_direction,clyde_box,clydedead,clydex,clydey,clyde_direction,player_x,player_y,direction,power,powerTimer=lifeLost()
            continue
        if (center_x-15 <=inky.centerx and center_x+15 >=inky.centerx) and (center_y-15 <=inky.centery and center_y+15 >=inky.centery):
            lives-=1
            ghostspeed,blinky_box,blinkydead,blinkyx,blinkyy,blinky_direction,pinky_box,pinkyx,pinkydead,pinkyy,pinky_direction,inky_box,inkydead,inkyx,inkyy,inky_direction,clyde_box,clydedead,clydex,clydey,clyde_direction,player_x,player_y,direction,power,powerTimer=lifeLost()
            continue
        if (center_x-15 <=clyde.centerx and center_x+15 >=clyde.centerx) and (center_y-15 <=clyde.centery and center_y+15 >=clyde.centery):
            lives-=1
            ghostspeed,blinky_box,blinkydead,blinkyx,blinkyy,blinky_direction,pinky_box,pinkyx,pinkydead,pinkyy,pinky_direction,inky_box,inkydead,inkyx,inkyy,inky_direction,clyde_box,clydedead,clydex,clydey,clyde_direction,player_x,player_y,direction,power,powerTimer=lifeLost()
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
    blinkydead=blinky.dead
    blinkyx=blinky.x
    blinkyy=blinky.y
    blinky_box=blinky.box
    pinkydead=pinky.dead
    pinkyx=pinky.x
    pinkyy=pinky.y
    pinky_box=pinky.box
    inkydead=inky.dead
    inkyx=inky.x
    inkyy=inky.y
    inky_box=inky.box
    clydedead=clyde.dead
    clydex=clyde.x
    clydey=clyde.y
    clyde_box=clyde.box

    '''pelletsVis=False
    for i in boards:
        if 8 in i:
            pelletsVis=True
            break
    if not pelletsVis:
        boards = initBoard.copy()
        ghostspeed,blinky_box,blinkydead,blinkyx,blinkyy,blinky_direction,pinky_box,pinkyx,pinkydead,pinkyy,pinky_direction,inky_box,inkydead,inkyx,inkyy,inky_direction,clyde_box,clydedead,clydex,clydey,clyde_direction,player_x,player_y,direction,power,powerTimer=lifeLost()
    '''

    if debug_on:
        debug_overlay.draw(screen, debug_views, (player_x, player_y, direction, queued_turn),
                           [("Blinky", blinkyx, blinkyy, blinky_direction),
                            ("Pinky", pinkyx, pinkyy, pinky_direction),
                            ("Inky", inkyx, inkyy, inky_direction),
                            ("Clyde", clydex, clydey, clyde_direction)])
    pygame.display.flip()
pygame.quit()