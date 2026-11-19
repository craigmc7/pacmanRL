"""Drawing for the viewer (watch.py): draw a Game onto a pygame Surface.

NOTE: pacmanGame.py still has its own copy of this drawing code (draw_board / draw_player /
draw_ghost / draw_score). It is copied, not imported, because importing pacmanGame starts the
game loop. Making pacmanGame use this module is a follow-up.

Layout is the human game's: a 758x800 window, 26x24 px tiles with a (758-30)//28 and
(800-50)//31 grid. HUD_HEIGHT extra pixels are added below for the viewer's status lines.
Asset paths are relative to the repo root (watch.py chdirs there).
"""
import math

import pygame

WIDTH = 758
HEIGHT = 800
HUD_HEIGHT = 70
TILE_W = (WIDTH - 30) // 28
TILE_H = (HEIGHT - 50) // 31


class Assets:
    """Sprites and font. Needs pygame.init() first (and a display for image loading to be safe)."""
    def __init__(self):
        size = (25, 23)
        self.player = [pygame.transform.scale(pygame.image.load(f"pacman-v3/assets/player_images/{i}.png"), size)
                       for i in range(1, 3)]
        self.ghosts = [pygame.transform.scale(pygame.image.load(f"pacman-v3/assets/ghost_images/{i}.png"), size)
                       for i in range(1, 7)]
        self.font = pygame.font.Font("freesansbold.ttf", 20)
        self.small_font = pygame.font.Font("freesansbold.ttf", 16)


def draw_ghost(screen, assets, ghost, power):
    # Eaten ghosts are eyes (5), frightened ones blue (4) unless they have just left the cage
    # (box), otherwise the ghost's own sprite (0-3 by id).
    if ghost.dead:
        screen.blit(assets.ghosts[5], (ghost.x, ghost.y))
    elif power and not ghost.box:
        screen.blit(assets.ghosts[4], (ghost.x, ghost.y))
    else:
        screen.blit(assets.ghosts[ghost.id], (ghost.x, ghost.y))


def draw_board(screen, level):
    tile_width, tile_height = TILE_W, TILE_H
    for i in range(len(level)):
        for j in range(len(level[i])):
            if level[i][j] == 7:
                pygame.draw.circle(screen, 'orange', ((j*tile_width)+ .5*tile_width, i*tile_height + .5*tile_height),4)
            if level[i][j] == 8:
                pygame.draw.circle(screen, 'orange', ((j*tile_width)+ .5*tile_width, i*tile_height + .5*tile_height),10)
            if level[i][j] == 1:
                pygame.draw.line(screen, 'blue',(j*tile_width,i*tile_height+.5*tile_height),(j*tile_width+tile_width,i*tile_height+.5*tile_height),4)
            if level[i][j] == 2:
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


def draw_player(screen, assets, player, frame):
    image = assets.player[(frame % 10) // 5]     # mouth opens/closes every 5 frames
    if player.direction == 0:
        screen.blit(image, (player.x, player.y))
    elif player.direction == 1:
        screen.blit(pygame.transform.flip(image, True, False), (player.x, player.y))
    elif player.direction == 2:
        screen.blit(pygame.transform.rotate(image, 90), (player.x, player.y))
    elif player.direction == 3:
        screen.blit(pygame.transform.rotate(image, 270), (player.x, player.y))


def draw_score(screen, assets, score):
    screen.blit(assets.font.render(f'Score: {score}', True, 'white'), [10, 760])


def draw_game(screen, assets, game, frame):
    """Draw the whole game area (maze, Pac-Man, ghosts, score, lives) onto a WIDTH x HEIGHT
    surface. `frame` only drives the mouth animation."""
    screen.fill('black')
    draw_board(screen, game.level)
    draw_player(screen, assets, game.player, frame)
    draw_score(screen, assets, game.score)
    for ghost in game.ghosts:
        draw_ghost(screen, assets, ghost, game.power)
    for i in range(game.lives):
        screen.blit(assets.player[0], (600 + 30 * i, 760))


def draw_hud(screen, assets, lines):
    """Status text lines in the strip below the game area (y from HEIGHT)."""
    for k, text in enumerate(lines):
        screen.blit(assets.small_font.render(text, True, 'white'), [10, HEIGHT + 4 + 20 * k])


def draw_banner(screen, assets, text):
    """Centred message over the maze (end-of-episode result)."""
    img = assets.font.render(text, True, 'yellow', 'black')
    screen.blit(img, img.get_rect(center=(WIDTH // 2, HEIGHT // 2)))
