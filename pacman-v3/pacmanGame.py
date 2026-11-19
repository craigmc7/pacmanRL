from board import boards
import pygame
import math
import collections
import random
import time

# Turning rules live in movement.py / tiles.py so they can be unit-tested
# (this file starts the game loop on import, so nothing here can be).
from movement import press, step, recheck_held
from tiles import RIGHT, LEFT, UP, DOWN, next_decision_tile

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
# The arrow key the player is currently holding (None if none), and the
# junction it was last judged against, so holding a key re-checks it each time
# a new junction comes into reach (movement.recheck_held).
held_key = None
held_tile = None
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

def bfs(grid, start, end):
    queue = collections.deque([[start]])
    seen = set([start])
    while queue:
        path = queue.popleft()
        x, y = path[-1]
        if x==end[0] and y==end[1]:
            return path
        for x2, y2 in ((x+1,y), (x-1,y), (x,y+1), (x,y-1)):
            if 0 <= x2 < 28 and 0 <= y2 < 31 and grid[y2][x2] in [0,7,8,9,'*'] and (x2, y2) not in seen:
                queue.append(path + [(x2, y2)])
                seen.add((x2, y2))

class Ghost:
    def __init__(self,ghostx,ghosty,speed,img,dead,id,direction,box):
        self.x=ghostx
        self.y=ghosty
        self.centerx = self.x+12
        self.centery = self.y+11
        self.spawn = self.check_spawn()
        self.speed = speed
        self.img=img
        self.dead = dead
        self.id=id
        self.box = box
        self.turns =self.check_collisions()
        self.rect=self.draw()
        self.direction = direction

    def draw(self):
        if self.dead:
            screen.blit(ghost_images[5],(self.x,self.y))
        elif power and not(self.box):
            screen.blit(ghost_images[4],(self.x,self.y))
        else:
            screen.blit(self.img,(self.x,self.y))
            pygame.draw.circle(screen,'red',(self.x,self.y),2)
            pygame.draw.circle(screen,'red',(self.x+tile_width,self.y+tile_height),2)
            pygame.draw.circle(screen,'red',(self.x+tile_width,self.y),2)
            pygame.draw.circle(screen,'red',(self.x,self.y+tile_height),2)
        return pygame.rect.Rect((self.centerx - 18, self.centery - 18), (25, 23))
    
    def get_ghost_pos():
        return 

    def check_collisions(self):
        if self.x < 0:
            self.x = width-75
        if self.x > width-75:
            self.x = 0
        self.turns = [False, False, False, False]
        tile_height = (height-50)//31
        tile_width = (width-30)//28
        up_path = level[((self.y+23)//tile_height)-1][(self.centerx//tile_width)]
        down_path = level[(self.y//tile_height)+1][(self.centerx//tile_width)]
        right_path = level[(self.centery//tile_height)][(self.x//tile_width)+1]
        left_path = level[(self.centery//tile_height)][((self.x+24)//tile_width)-1]
        if left_path in valid_path:
            self.turns[1] = True
        if right_path in valid_path:
            self.turns[0] = True
        if up_path in valid_path or up_path==9:
            self.turns[2] = True
        if down_path in valid_path or (down_path==9 and self.dead):
            self.turns[3] = True
        return self.turns
    
    def check_spawn(self):
        if 330<self.x<370 and 310<self.y<340:
            return True
        return False
    
    def move_blinky(self,center_x,center_y):
        if self.spawn:
            self.direction=2
            return self.direction
        tile_height = (height-50)//31
        tile_width = (width-30)//28
        if not(self.turns[self.direction]):
            path = bfs(boards,(self.centerx//tile_width,self.centery//tile_height),(center_x//tile_width,center_y//tile_height))
            if len(path) > 1:
                if path[1][0] > path[0][0]:
                    self.direction=0
                if path[1][0] < path[0][0]:
                    self.direction=1
                if path[1][1] < path[0][1]:
                    self.direction=2
                if path[1][1] > path[0][1]:
                    self.direction=3
        else:
            if self.y//tile_height==(self.y+23)//tile_height and self.x//tile_width ==(self.x+24)//tile_width:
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
                randDirection = random.sample(valid_directions,1)
                self.direction = randDirection[0]
        return self.direction
    
    def move_pinky(self,center_x,center_y,player_direction):
        if self.spawn:
            self.direction=2
            return self.direction
        tile_height = (height-50)//31
        tile_width = (width-30)//28
        validTarget = False
        buffer = 4
        if not(self.turns[self.direction]):
            while not(validTarget):
                if player_direction == 0:
                    targetx = center_x//tile_width + buffer
                    targety=center_y//tile_height
                if player_direction == 1:
                    targetx = center_x//tile_width -buffer
                    targety=center_y//tile_height
                if player_direction == 2:
                    targetx = center_x//tile_width
                    targety=center_y//tile_height -buffer
                if player_direction == 3:
                    targetx = center_x//tile_width
                    targety=center_y//tile_height +buffer
                if 0<=targetx<28 and 0<=targety<31 and boards[targety][targetx] in [0,7,8,9,'*']:
                    validTarget = True
                else:
                    buffer -=1
            path = bfs(boards,(self.centerx//tile_width,self.centery//tile_height),(targetx,targety))
            if len(path) > 1:
                if path[1][0] > path[0][0]:
                    self.direction=0
                if path[1][0] < path[0][0]:
                    self.direction=1
                if path[1][1] < path[0][1]:
                    self.direction=2
                if path[1][1] > path[0][1]:
                    self.direction=3
        else:
            if self.y//tile_height==(self.y+23)//tile_height and self.x//tile_width ==(self.x+24)//tile_width:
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
                randDirection = random.sample(valid_directions,1)
                self.direction = randDirection[0]
        return self.direction
    
    def move_inky(self,center_x,center_y):
        if self.spawn:
            self.direction=2
            return self.direction
        if not self.turns[self.direction]:
            x_vector = 2*(center_x-self.centerx)
            y_vector = 2*(center_y-self.centery)
            target_x=(x_vector+self.centerx)//tile_width
            target_y=(y_vector+self.centery)//tile_height
            if target_x >= 27:
                target_x=26
            if target_x<=0:
                target_x=1
            if target_y >= 30:
                target_y=29
            if target_y<=0:
                target_y=1
            tempCounter=1
            while boards[target_y][target_x] not in [0,7,8,'*']:
                if 0<tempCounter+target_y<31:
                    if boards[target_y+tempCounter][target_x] in [0,7,8,'*']:
                        target_y+=tempCounter
                if 0<tempCounter-target_y<31:
                    if boards[target_y-tempCounter][target_x] in [0,7,8,'*']:
                        target_y-=tempCounter
                if 0<tempCounter+target_x<28:
                    if boards[target_y][target_x+tempCounter] in [0,7,8,'*']:
                        target_x+=tempCounter
                if 0<tempCounter+target_x<28:
                    if boards[target_y][target_x-tempCounter] in [0,7,8,'*']:
                        target_x-=tempCounter
                tempCounter+=1
            try:
                path = bfs(boards,(self.centerx//tile_width,self.centery//tile_height),(target_x,target_y))
                if len(path) > 1:
                    if path[1][0] > path[0][0]:
                        self.direction=0
                    if path[1][0] < path[0][0]:
                        self.direction=1
                    if path[1][1] < path[0][1]:
                        self.direction=2
                    if path[1][1] > path[0][1]:
                        self.direction=3
            except TypeError:
                print(target_x,target_y,boards[target_y][target_x])
                time.sleep(30)
        else:
            if self.y//tile_height==(self.y+23)//tile_height and self.x//tile_width ==(self.x+24)//tile_width:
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
                randDirection = random.sample(valid_directions,1)
                self.direction = randDirection[0]
        return self.direction

    
    def move_clyde(self,center_x,center_y):
        if self.spawn:
            self.direction=2
            return self.direction
        tile_height = (height-50)//31
        tile_width = (width-30)//28
        if not(self.turns[self.direction]):
            path = bfs(boards,(self.centerx//tile_width,self.centery//tile_height),(center_x//tile_width,center_y//tile_height))
            if len(path)>=9:
                if path[1][0] > path[0][0]:
                    self.direction=0
                if path[1][0] < path[0][0]:
                    self.direction=1
                if path[1][1] < path[0][1]:
                    self.direction=2
                if path[1][1] > path[0][1]:
                    self.direction=3
            else:
                path = bfs(boards,(self.centerx//tile_width,self.centery//tile_height),(1,29))
                if len(path)>1:
                    if path[1][0] > path[0][0]:
                        self.direction=0
                    if path[1][0] < path[0][0]:
                        self.direction=1
                    if path[1][1] < path[0][1]:
                        self.direction=2
                    if path[1][1] > path[0][1]:
                        self.direction=3
        else:
            if self.y//tile_height==(self.y+23)//tile_height and self.x//tile_width ==(self.x+24)//tile_width:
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
                randDirection = random.sample(valid_directions,1)
                self.direction = randDirection[0]
        return self.direction
    
    def dead_move(self):
        if 340 <self.x< 365 and 286<self.y<290:
            return 3
        elif self.x//tile_width == 338//tile_width and self.y//tile_height == 312//tile_height:
            self.dead=False
            self.direction = 2
            self.y=312
            self.x=338
            self.box=True
            return 2
        else:
            path = bfs(boards,(self.centerx//tile_width,self.centery//tile_height),(338//tile_width,312//tile_height))
            if len(path) > 1:
                if self.y-5<=(self.y//tile_height)*tile_height<=self.y+5:
                    if path[1][0] > path[0][0]:
                        self.direction=0
                    if path[1][0] < path[0][0]:
                        self.direction=1
                if self.x-5<=(self.x//tile_width)*tile_width<=self.x+5:
                    if path[1][1] < path[0][1]:
                        self.direction=2
                    if path[1][1] > path[0][1]:
                        self.direction=3
        return self.direction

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
    global queued_turn, held_tile
    queued_turn = None      # a turn queued before dying must not survive the respawn
    held_tile = None        # a key still held gets judged afresh from the respawn point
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
    blinky = Ghost(blinkyx,blinkyy,ghostspeed,ghost_images[0],blinkydead,0,blinky_direction,blinky_box)
    pinky = Ghost(pinkyx,pinkyy,ghostspeed,ghost_images[1],pinkydead,1,pinky_direction,pinky_box)
    inky = Ghost(inkyx,inkyy,ghostspeed,ghost_images[2],inkydead,2,inky_direction,inky_box)
    clyde = Ghost(clydex,clydey,ghostspeed,ghost_images[3],clydedead,3,clyde_direction,clyde_box)
    if blinky.box:
        blinky.speed=2
    if pinky.box:
        pinky.speed=2
    if inky.box:
        inky.speed=2
    if clyde.box:
        clyde.speed=2
    if blinky.dead:
        blinky.speed=3
        blinky_direction = blinky.dead_move()
        if blinky_direction == 0 and blinky.turns[0]:
            blinky.x+=blinky.speed
        if blinky_direction == 1 and blinky.turns[1]:
            blinky.x-=blinky.speed
        if blinky_direction == 2 and blinky.turns[2]:
            blinky.y-=blinky.speed
        if blinky_direction == 3 and blinky.turns[3]:
            blinky.y+=blinky.speed
    else:
        blinky_direction=blinky.move_blinky(center_x,center_y)
        if blinky_direction == 0 and blinky.turns[0]:
            blinky.x+=blinky.speed
        if blinky_direction == 1 and blinky.turns[1]:
            blinky.x-=blinky.speed
        if blinky_direction == 2 and blinky.turns[2]:
            blinky.y-=blinky.speed
        if blinky_direction == 3 and blinky.turns[3]:
            blinky.y+=blinky.speed
    if pinky.dead:
        pinky_direction=pinky.dead_move()
        pinky.speed=3
        if pinky_direction == 0 and pinky.turns[0]:
            pinky.x+=pinky.speed
        if pinky_direction == 1 and pinky.turns[1]:
            pinky.x-=pinky.speed
        if pinky_direction == 2 and pinky.turns[2]:
            pinky.y-=pinky.speed
        if pinky_direction == 3 and pinky.turns[3]:
            pinky.y+=pinky.speed
    else:
        pinky_direction=pinky.move_pinky(center_x,center_y,direction)
        if pinky_direction == 0 and pinky.turns[0]:
            pinky.x+=pinky.speed
        if pinky_direction == 1 and pinky.turns[1]:
            pinky.x-=pinky.speed
        if pinky_direction == 2 and pinky.turns[2]:
            pinky.y-=pinky.speed
        if pinky_direction == 3 and pinky.turns[3]:
            pinky.y+=pinky.speed
    if inky.dead:
        inky.speed=3
        inky_direction=inky.dead_move()
        if inky_direction == 0 and inky.turns[0]:
            inky.x+=inky.speed
        if inky_direction == 1 and inky.turns[1]:
            inky.x-=inky.speed
        if inky_direction == 2 and inky.turns[2]:
            inky.y-=inky.speed
        if inky_direction == 3 and inky.turns[3]:
            inky.y+=inky.speed
    else:
        inky_direction=inky.move_inky(center_x,center_y)
        if inky_direction == 0 and inky.turns[0]:
            inky.x+=inky.speed
        if inky_direction == 1 and inky.turns[1]:
            inky.x-=inky.speed
        if inky_direction == 2 and inky.turns[2]:
            inky.y-=inky.speed
        if inky_direction == 3 and inky.turns[3]:
            inky.y+=inky.speed
    if clyde.dead:
        clyde.speed=3
        clyde_direction=clyde.dead_move()
        if clyde_direction == 0 and clyde.turns[0]:
            clyde.x+=clyde.speed
        if clyde_direction == 1 and clyde.turns[1]:
            clyde.x-=clyde.speed
        if clyde_direction == 2 and clyde.turns[2]:
            clyde.y-=clyde.speed
        if clyde_direction == 3 and clyde.turns[3]:
            clyde.y+=clyde.speed
    else:
        clyde_direction=clyde.move_clyde(center_x,center_y)
        if clyde_direction == 0 and clyde.turns[0]:
            clyde.x+=clyde.speed
        if clyde_direction == 1 and clyde.turns[1]:
            clyde.x-=clyde.speed
        if clyde_direction == 2 and clyde.turns[2]:
            clyde.y-=clyde.speed
        if clyde_direction == 3 and clyde.turns[3]:
            clyde.y+=clyde.speed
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
                held_key = KEY_TO_DIRECTION[event.key]
                direction, queued_turn = press(player_x, player_y, direction, queued_turn,
                                               held_key, level, valid_path)
                held_tile = next_decision_tile(player_x, player_y, direction)
            if event.key == pygame.K_a:
                print("box",blinky.box,pinky.box,inky.box,clyde.box,"dead",blinky.dead,pinky.dead,inky.dead,clyde.dead,"speed",blinky.speed,pinky.speed,inky.speed,clyde.speed,"direction",blinky.direction,pinky.direction,inky.direction,clyde.direction)
        if event.type == pygame.KEYUP:
            # Letting go only matters for "holding": it stops the key being
            # re-checked at later junctions. It does NOT cancel a turn that
            # is already queued (the old code threw away the pending
            # direction on any release, part of why turns felt bad).
            if KEY_TO_DIRECTION.get(event.key) == held_key:
                held_key = None

    # A key that is still held gets another chance at each new junction.
    direction, queued_turn, held_tile = recheck_held(
        player_x, player_y, direction, queued_turn, held_key, held_tile, level, valid_path)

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

    pygame.display.flip()
pygame.quit()