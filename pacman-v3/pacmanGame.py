from board import boards
import pygame
import math

# All the game's logic lives in game.py (Game.tick runs one frame, no pygame). This file is
# only the pygame front-end: window, images, drawing, key events, the clock.
from tiles import RIGHT, LEFT, UP, DOWN
import debug_overlay
from game import Game

pygame.init()

width=758
height=800

tile_height = (height-50)//31
tile_width = (width-30)//28

screen=pygame.display.set_mode([width,height])
timer=pygame.time.Clock()
fps=60
font = pygame.font.Font('freesansbold.ttf', 20)
player_images = []
for i in range(1,3):
    player_images.append(pygame.transform.scale(pygame.image.load(f"pacman-v3/assets/player_images/{i}.png"),(25,23)))
ghost_images = []
for i in range(1,7):
    ghost_images.append(pygame.transform.scale(pygame.image.load(f'pacman-v3/assets/ghost_images/{i}.png'),(25,23)))
counter=0

# Every piece of game state (Pac-Man, ghosts, maze, score, lives, power) lives in `game`.
# Pac-Man starts exactly centred in tile column 14 / row 23 (see player.py).
game = Game(boards)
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

GHOST_NAMES = ("Blinky", "Pinky", "Inky", "Clyde")

def draw_ghost(ghost, power):
    # Which sprite: eaten ghosts are eyes (5), frightened ones blue (4) unless they have
    # just left the cage (box), otherwise the ghost's own sprite (0-3 by id).
    if ghost.dead:
        screen.blit(ghost_images[5],(ghost.x,ghost.y))
    elif power and not(ghost.box):
        screen.blit(ghost_images[4],(ghost.x,ghost.y))
    else:
        screen.blit(ghost_images[ghost.id],(ghost.x,ghost.y))

def draw_board(level):
    tile_height = (height-50)//31
    tile_width = (width-30)//28
    for i in range(len(level)):
        for j in range(len(level[i])):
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
    player = game.player
    if player.direction == 0:
        screen.blit(player_images[counter//5], (player.x,player.y))
    elif player.direction == 1:
        screen.blit(pygame.transform.flip(player_images[counter//5],True,False), (player.x,player.y))
    elif player.direction == 2:
        screen.blit(pygame.transform.rotate(player_images[counter//5],90), (player.x,player.y))
    elif player.direction == 3:
        screen.blit(pygame.transform.rotate(player_images[counter//5],270), (player.x,player.y))

run=True
while run:
    timer.tick(fps)
    if counter < 9:
        counter+=1
    else:
        counter=0

    screen.fill('black')
    draw_board(game.level)
    draw_player()
    draw_score(game.score)
    # Ghosts are drawn at their start-of-frame position and with the power flag as it was
    # before this frame's pellet, so this happens before tick().
    for ghost in game.ghosts:
        draw_ghost(ghost, game.power)
    # Collect this frame's arrow-key presses as direction codes; game.tick applies them
    # (after the ghosts have moved, as before). F3 / 1-3 only change what is drawn.
    presses = []
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            run=False
        if event.type == pygame.KEYDOWN:
            if event.key in KEY_TO_DIRECTION:
                presses.append(KEY_TO_DIRECTION[event.key])
            if event.key == pygame.K_F3:
                # One toggle per press (KEYDOWN, not polling). F3 is not an
                # arrow key, so it never reaches the game.
                debug_on = not debug_on
            if debug_on and event.key in debug_overlay.VIEW_KEYS:
                # Only while debug is on; not an arrow key, so it never reaches the game.
                view = debug_overlay.VIEW_KEYS[event.key]
                debug_views[view] = not debug_views[view]

    game.tick(presses)
    if game.game_over:
        run=False       # checked first: the fatal frame also has died=True
        continue
    if game.won:
        run=False       # all pellets eaten; checked before `died` like game_over
        continue
    if game.died:
        continue        # as before: no lives drawing and no flip on the frame Pac-Man dies
    livesx=600
    livesBuffer=0
    for i in range(game.lives):
        livesx=600+livesBuffer
        screen.blit(player_images[0], (livesx,760))
        livesBuffer+=30

    if debug_on:
        player = game.player
        debug_overlay.draw(screen, debug_views, (player.x, player.y, player.direction, player.queued_turn),
                           [(name, ghost.x, ghost.y, ghost.direction) for name, ghost in zip(GHOST_NAMES, game.ghosts)])
    pygame.display.flip()
pygame.quit()
