from board import boards
import pygame
import math
import collections
import random
import time
import math
from pygame import Rect
import threading
import copy
import numpy as np
from floodfill import floodFill
import gymnasium as gym
from gymnasium import spaces

pygame.init()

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

class pacmanNoGhost(gym.Env):
    def __init__(self,w=758,h=800,render=True,training=True,framerate=240):
        self.render=render
        self.training=training
        self.framerate=framerate
        self.initialboard=copy.deepcopy(boards)
        self.w=w
        self.h=h
        self.board=copy.deepcopy(boards)
        self.player_images=self.getplayerimages()
        self.ghost_images=self.getghostimages()
        self.tile_height = (self.h-50)//31
        self.tile_width = (self.w-30)//28
        self.counter=0
        self.valid_path=[0,7,8]
        #(ghostx,ghosty,speed,ghostimg,dead,box,)
        #self.spawnghosts() #(338,264,2,self.ghost_images[0],False,0,False,self.display,self.tile_width,self.tile_height,self.ghost_images,False,self.board,self.valid_path,self.w,self.h)
        self.display=pygame.display.set_mode((self.w,self.h))
        self.clock=pygame.time.Clock()
        pygame.display.set_caption('Pacman')
        self.reset()
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(5,), dtype=np.float32)
        self.action_space=spaces.Discrete(5)

    def getplayerimages(self):
        player_images = []
        for i in range(1,3):
            player_images.append(pygame.transform.scale(pygame.image.load(f"pacman-v3\\assets\\player_images\\{i}.png"),(25,23)))
        return player_images
    
    def getghostimages(self):
        ghost_images = []
        for i in range(1,7):
            ghost_images.append(pygame.transform.scale(pygame.image.load(f'pacman-v3\\assets\\ghost_images\\{i}.png'),(25,23)))
        return ghost_images
    
    def reset(self,**kwargs):
        self.time_steps=0
        self.board=copy.deepcopy(self.initialboard)
        self.direction=0
        self.x=355
        self.y=552
        self.centerx = math.floor(self.x + .5*(self.w-30)//28)
        self.centery =math.floor(self.y + .5*(self.h-50)//31)
        self.tileX = self.centerx//self.tile_width
        self.tileY = self.centery//self.tile_height
        self.score=0
        self.frame_iteration=0
        self.power=False
        self.pacmanRect=Rect(self.x,self.y,self.tile_width,self.tile_height)
        #self.spawnghosts()
        self.timer=False
        self.state = np.zeros(5)
        info = {}
        return self.state,info

    def spawnghosts(self):
        #spawnblinky
        self.blinky = Ghost(338,264,2,self.ghost_images[0],False,0,0,False,self.tile_width,self.tile_height,self.board,self.valid_path,self.w,self.h,355,552,0,False)
        #spawnpinky
        self.pinky = Ghost(338,312,2,self.ghost_images[1],False,1,2,False,self.tile_width,self.tile_height,self.board,self.valid_path,self.w,self.h,355,552,0,False)
        #spawninky
        self.inky = Ghost(364,312,2,self.ghost_images[2],False,2,2,False,self.tile_width,self.tile_height,self.board,self.valid_path,self.w,self.h,355,552,0,False)
        #spawnclyde
        self.clyde = Ghost(364,336,2,self.ghost_images[3],False,3,2,False,self.tile_width,self.tile_height,self.board,self.valid_path,self.w,self.h,355,552,0,False)
        pass

    def ghostcollision(self,x,y,centerx,centery):
        if x < 0:
            x = self.w-75
        if x > self.w-75:
            x = 0
        turns = [False, False, False, False]
        up_path = self.board[((y+23)//self.tile_height)-1][(centerx//self.tile_width)]
        down_path = self.board[(y//self.tile_height)+1][(centerx//self.tile_width)]
        right_path = self.board[(centery//self.tile_height)][(x//self.tile_width)+1]
        left_path = self.board[(centery//self.tile_height)][((x+24)//self.tile_width)-1]
        if left_path in self.valid_path:
            turns[1] = True
        if right_path in self.valid_path:
            turns[0] = True
        if up_path in self.valid_path or up_path==9:
            turns[2] = True
        if down_path in self.valid_path or (down_path==9 and self.blinky.dead):
            turns[3] = True
        return turns

    def draw_board(self,level):
        tile_height = (self.h-50)//31
        tile_width = (self.w-30)//28
        for i in range(len(level)):
            for j in range(len(level[i])):
                if level[i][j] == 7:
                    pygame.draw.circle(self.display, 'orange', ((j*tile_width)+ .5*tile_width, i*tile_height + .5*tile_height),4)
                if level[i][j] == 8:
                    pygame.draw.circle(self.display, 'orange', ((j*tile_width)+ .5*tile_width, i*tile_height + .5*tile_height),10)
                if level[i][j] ==1:
                    pygame.draw.line(self.display, 'blue',(j*tile_width,i*tile_height+.5*tile_height),(j*tile_width+tile_width,i*tile_height+.5*tile_height),4)
                if level[i][j] ==2:
                    pygame.draw.line(self.display, 'blue',(j*tile_width+.5*tile_width,i*tile_height),(j*tile_width+.5*tile_width,i*tile_height+tile_height),4)
                if level[i][j] == 4:
                    pygame.draw.arc(self.display,'blue',[(j*tile_width) - .5*tile_width+2, i*tile_height + .5*tile_height,tile_width,tile_height], 0,math.pi/2,4)
                if level[i][j] == 3:
                    pygame.draw.arc(self.display,'blue',[(j*tile_width) + .5*tile_width-1, i*tile_height + .5*tile_height,tile_width,tile_height], math.pi/2,math.pi,4)
                if level[i][j] == 5:
                    pygame.draw.arc(self.display,'blue',[(j*tile_width) + .5*tile_width-1, i*tile_height - .5*tile_height+2,tile_width,tile_height], math.pi,1.5*math.pi,4)
                if level[i][j] == 6:
                    pygame.draw.arc(self.display,'blue',[(j*tile_width) - .5*tile_width+1, i*tile_height - .5*tile_height+1,tile_width,tile_height], math.pi*1.5,2*math.pi,4)
                if level[i][j] == 9:
                    pygame.draw.line(self.display, 'pink',(j*tile_width,i*tile_height+.5*tile_height),(j*tile_width+tile_width,i*tile_height+.5*tile_height),4)


    def step(self,action):
        self.newTile=False
        truncated = False
        info ={}
        self.time_steps+=1
        self.state = self.get_state()
        self.validmove=False
        self.tileX = self.centerx//self.tile_width
        self.tileY = self.centery//self.tile_height
        self.frame_iteration+=1
        self.changeDirection=False
        self.move(action)
        print(self.tile_width)
        print(self.tile_height)
        if self.newTile:
            print(self.direction)
        newDistanceToPellet = self.getPelletDist()
        #if not self.training:
            #print(self.pelletDirec)
        #self.move_ghost()
        gameover=False
        reward=0
        self.moveTowardCounter=0
        if self.newTile and newDistanceToPellet >= self.pelletDist and newDistanceToPellet != -1 and self.pelletDist!=-1:
            reward-=5
            
        if self.newTile and newDistanceToPellet < self.pelletDist and newDistanceToPellet != -1 and self.pelletDist!=-1:
            reward+=5
        '''
        if self.pelletDirec==action:
            self.moveTowardCounter+=1
            reward+=(.1*self.moveTowardCounter)
        elif self.pelletDirec==4:
            pass
        else:
            self.moveTowardCounter=0
        if not self.validmove:
            reward-=5
        if self.is_collision():
            gameover=True
            reward=-100
            return reward,gameover,self.score
        '''
        if self.pelletScore(self.centerx,self.centery):
            self.score+=10
            reward+=10
        
        if self.power:
            if not self.timer:
                self.power = False
                self.endPower()
        
#        if self.danger((self.x,self.y),(self.blinky.x,self.blinky.y)):
#            reward-=5
#        if self.danger((self.x,self.y),(self.pinky.x,self.pinky.y)):
#            reward-=5
#        if self.danger((self.x,self.y),(self.inky.x,self.inky.y)):
#            reward-=5
 #       if self.danger((self.x,self.y),(self.clyde.x,self.clyde.y)):
#            reward-=5

        if self.powerPellet(self.centerx,self.centery):
            self.score+=50
            reward+=50
            self.power=True
            self.timer=True
            #self.initPower()
        if self.time_steps>=1000 and self.training:
            gameover=True
            return self.state,reward,gameover,truncated,info
        if self.render:
            self._update_ui()
            self.clock.tick(self.framerate)
        if self.counter<9:
            self.counter+=1
        else:
            self.counter=0
        return self.state,reward,gameover,truncated,info

    def _update_ui(self):
        self.display.fill('black')
        self.draw_board(self.board)
        self.draw_player()
        #self.draw_ghosts()
        pygame.display.flip()

    def draw_ghosts(self):
        if self.power:
            self.display.blit(self.ghost_images[4],(self.blinky.x,self.blinky.y))
            self.display.blit(self.ghost_images[4],(self.pinky.x,self.pinky.y))
            self.display.blit(self.ghost_images[4],(self.inky.x,self.inky.y))
            self.display.blit(self.ghost_images[4],(self.clyde.x,self.clyde.y))
        else:
            if self.blinky.dead:
                self.display.blit(self.ghost_images[5],(self.blinky.x,self.blinky.y))
            else:
                self.display.blit(self.blinky.img,(self.blinky.x,self.blinky.y))
            if self.pinky.dead:
                self.display.blit(self.ghost_images[5],(self.pinky.x,self.pinky.y))
            else:
                self.display.blit(self.pinky.img,(self.pinky.x,self.pinky.y))
            if self.inky.dead:
                self.display.blit(self.ghost_images[5],(self.inky.x,self.inky.y))
            else:
                self.display.blit(self.inky.img,(self.inky.x,self.inky.y))
            if self.clyde.dead:
                self.display.blit(self.ghost_images[5],(self.clyde.x,self.clyde.y))
            else:
                self.display.blit(self.clyde.img,(self.clyde.x,self.clyde.y))
        pass

    def draw_player(self):
        if self.direction == 0:
            self.display.blit(self.player_images[self.counter//5], (self.x,self.y))
        elif self.direction == 1:
            self.display.blit(pygame.transform.flip(self.player_images[self.counter//5],True,False), (self.x,self.y))
        elif self.direction == 2:
            self.display.blit(pygame.transform.rotate(self.player_images[self.counter//5],90), (self.x,self.y))
        elif self.direction == 3:
            self.display.blit(pygame.transform.rotate(self.player_images[self.counter//5],270), (self.x,self.y))
        
    def pelletScore(self,centerx,centery):
        currTile = self.board[centery//self.tile_height][(centerx//self.tile_width)]
        if currTile == 7:
            self.board[centery//self.tile_height][(centerx//self.tile_width)] = 0
            return True
        return False
    
    def powerPellet(self,centerx,centery):
        currTile = self.board[centery//self.tile_height][(centerx//self.tile_width)]
        if currTile == 8:
            self.board[centery//self.tile_height][(centerx//self.tile_width)] = 0
            return True
        return False
    
    def initPower(self):
        self.blinky.ghostpower=True
        self.pinky.ghostpower=True
        self.inky.ghostpower=True
        self.clyde.ghostpower=True
        self.blinky.speed=1
        self.pinky.speed=1
        self.inky.speed=1
        self.clyde.speed=1
        timer_thread = threading.Thread(target=self.countdown_timer, args=(7,))
        timer_thread.start()

    
    def endPower(self):
        self.blinky.ghostpower=False
        self.pinky.ghostpower=False
        self.inky.ghostpower=False
        self.clyde.ghostpower=False
        self.blinky.speed=2
        self.pinky.speed=2
        self.inky.speed=2
        self.clyde.speed=2
        self.checkGhostLocation()

    def checkGhostLocation(self):
        if self.blinky.x%2!=0:
            self.blinky.x+=1
        if self.blinky.y%2!=0:
            self.blinky.y+=1
        if self.pinky.x%2!=0:
            self.pinky.x+=1
        if self.pinky.y%2!=0:
            self.pinky.y+=1
        if self.inky.x%2!=0:
            self.inky.x+=1
        if self.inky.y%2!=0:
            self.inky.y+=1
        if self.clyde.x%2!=0:
            self.clyde.x+=1
        if self.clyde.y%2!=0:
            self.clyde.y+=1
    
    def countdown_timer(self,seconds):
        end_time = time.time() + seconds
        while time.time() < end_time:
            remaining = int(end_time - time.time())
            time.sleep(0.1)
        self.timer=False

    def is_collision(self):
        if self.pacmanRect.colliderect(self.blinky.rect):
            if self.power:
                self.blinky.dead = True
                return False
            return True
        if self.pacmanRect.colliderect(self.pinky.rect):
            if self.power:
                self.pinky.dead=True
                return False
            return True
        if self.pacmanRect.colliderect(self.inky.rect):
            if self.power:
                self.inky.dead=True
                return False
            return True
        if self.pacmanRect.colliderect(self.clyde.rect):
            if self.power:
                self.clyde.dead=True
                return False
            return True
        pass

    def danger(self,pacmanpoint,ghostpoint):
        distance = math.dist(pacmanpoint,ghostpoint)
        if distance < 150:
            return True
        else:
            return False

    def check_position(self,playerx,playery):
        turns = [False,False,False,False]
        up_path = self.board[((playery+23)//self.tile_height)-1][(self.centerx//self.tile_width)]
        down_path = self.board[(playery//self.tile_height)+1][(self.centerx//self.tile_width)]
        right_path = self.board[(self.centery//self.tile_height)][(playerx//self.tile_width)+1]
        left_path = self.board[(self.centery//self.tile_height)][((playerx+24)//self.tile_width)-1]
        if left_path in self.valid_path:
            turns[1] = True
        if right_path in self.valid_path:
            turns[0] = True
        if up_path in self.valid_path:
            turns[2] = True
        if down_path in self.valid_path:
            turns[3] = True
        return turns

    def move(self,action):
        if action == None:
            action = 4
        nextDirection=action
        valid_moves = self.check_position(self.x,self.y)
        for event in pygame.event.get():
            if event.type==pygame.QUIT:
                pygame.quit()
                quit()
            if event.type ==pygame.KEYDOWN:
                if event.key==pygame.K_1:
                    pygame.draw.circle(self.display, 'red', ((self.pelletx*self.tile_width)+ .5*self.tile_width, self.pellety*self.tile_height + .5*self.tile_height),4)
                    pygame.display.flip()
                    print(self.pelletx,self.pellety,self.pelletDist)
                    time.sleep(1)
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_RIGHT:
                    nextDirection = 0
                if event.key == pygame.K_LEFT:
                    nextDirection = 1
                if event.key == pygame.K_UP:
                    nextDirection = 2
                if event.key == pygame.K_DOWN:
                    nextDirection = 3
            if event.type == pygame.KEYUP:
                if event.key == pygame.K_RIGHT:
                    nextDirection = self.direction
                if event.key == pygame.K_LEFT:
                    nextDirection = self.direction
                if event.key == pygame.K_UP:
                    nextDirection = self.direction
                if event.key == pygame.K_DOWN:
                    nextDirection = self.direction
        if nextDirection != 4:
            if valid_moves[nextDirection] and ((self.y//self.tile_height == (self.y+23)//self.tile_height and nextDirection in [0,1]) or (self.x//self.tile_width == (self.x+24)//self.tile_width and nextDirection in [2,3])):
                self.direction=nextDirection
                self.validmove=True
        if nextDirection==4 and valid_moves[self.direction]:
            self.validmove=True
        if valid_moves[self.direction]:
            if self.y//self.tile_height == (self.y+23)//self.tile_height:
                if self.direction == 0:
                    self.x+=2
                    self.direction=0
                if self.direction == 1:
                    self.x-=2
                    self.direction=1
            if self.x//self.tile_width == (self.x+24)//self.tile_width:
                if self.direction == 2:
                    self.y-=2
                    self.direction=2
                if self.direction == 3:
                    self.y+=2
                    self.direction=3
        self.pacmanRect.x=self.x
        self.pacmanRect.y=self.y
        self.centerx = math.floor(self.x + .5*(self.w-30)//28)
        self.centery =math.floor(self.y + .5*(self.h-50)//31)
        tileX = self.centerx//self.tile_width
        tileY = self.centery//self.tile_height
        if self.tileX!=tileX or self.tileY!=tileY:
            self.newTile=True

    def get_state(self):
        try:
            self.currentTileX = self.centerx//self.tile_width
            self.currentTileY=self.centery//self.tile_height
            self.pelletx,self.pellety=floodFill(self.board,self.currentTileX,self.currentTileY)
            pelletPath = bfs(self.board,(self.currentTileX,self.currentTileY),(self.pelletx,self.pellety))
            self.pelletDist = len(pelletPath)-1
            if pelletPath[0][0] < pelletPath[1][0]:
                self.pelletDirec=1
            if pelletPath[0][1] < pelletPath[1][1]:
                self.pelletDirec=3
            if pelletPath[0][0] > pelletPath[1][0]:
                self.pelletDirec=0
            if pelletPath[0][1] > pelletPath[1][1]:
                self.pelletDirec=2
        except IndexError:
            self.pelletx,self.pellety,self.pelletDist = (-1,-1,-1)
        pacman_state = [self.tileX, self.tileY,self.direction]
        pellet_data=[self.pelletDist,self.pelletDirec]
        state = np.array(pacman_state + pellet_data,dtype=int)
        return state
    
    def getPelletDist(self):
        try:
            currentTileX = self.centerx//self.tile_width
            currentTileY=self.centery//self.tile_height
            pelletx,pellety=floodFill(self.board,self.currentTileX,self.currentTileY)
            pelletDist = len(bfs(self.board,(currentTileX,currentTileY),(pelletx,pellety)))-1
        except IndexError:
            print('error')
            pelletx,pellety,pelletDist = (-1,-1,-1)
        return pelletDist

    def move_ghost(self):
        if self.blinky.spawn and self.blinky.dead:
            self.blinky.x=312
            self.blinky.y=338
            self.blinky.speed = 2
            self.blinky.img=self.ghost_images[0]
            self.blinky.direction=2
            self.blinky.dead=False
            self.blinky.rect=Rect(self.blinky.x,self.blinky.y,self.tile_width,self.tile_height)
        if self.blinky.dead:
            self.blinky.speed=3
            self.blinky.dead_move()
        else:
            self.blinky.generalGhostMove()
        if self.blinky.direction == 0 and self.blinky.turns[0]:
            self.blinky.x+=self.blinky.speed
        if self.blinky.direction == 1 and self.blinky.turns[1]:
            self.blinky.x-=self.blinky.speed
        if self.blinky.direction == 2 and self.blinky.turns[2]:
            self.blinky.y-=self.blinky.speed
        if self.blinky.direction == 3 and self.blinky.turns[3]:
                self.blinky.y+=self.blinky.speed
        self.blinky=Ghost(self.blinky.x,self.blinky.y,self.blinky.speed,self.blinky.img,self.blinky.dead,self.blinky.id,self.blinky.direction,self.blinky.box,self.blinky.tile_width,self.blinky.tile_height,self.blinky.board,self.blinky.valid_path,self.w,self.h,self.centerx,self.centery,self.direction,self.blinky.ghostpower)
        if self.pinky.spawn and self.pinky.dead:
            self.pinky.x=312
            self.pinky.y=338
            self.pinky.speed = 2
            self.pinky.img=self.ghost_images[1]
            self.pinky.direction=2
            self.pinky.dead=False
            self.pinky.rect=Rect(self.pinky.x,self.pinky.y,self.tile_width,self.tile_height)
        if self.pinky.dead:
            self.pinky.speed=3
            self.pinky.dead_move()
        else:
            self.pinky.generalGhostMove()
        if self.pinky.direction == 0 and self.pinky.turns[0]:
            self.pinky.x+=self.pinky.speed
        if self.pinky.direction == 1 and self.pinky.turns[1]:
            self.pinky.x-=self.pinky.speed
        if self.pinky.direction == 2 and self.pinky.turns[2]:
            self.pinky.y-=self.pinky.speed
        if self.pinky.direction == 3 and self.pinky.turns[3]:
            self.pinky.y+=self.pinky.speed
        self.pinky=Ghost(self.pinky.x,self.pinky.y,self.pinky.speed,self.pinky.img,self.pinky.dead,self.pinky.id,self.pinky.direction,self.pinky.box,self.pinky.tile_width,self.pinky.tile_height,self.pinky.board,self.pinky.valid_path,self.pinky.w,self.pinky.h,self.pinky.pacmanx,self.pinky.pacmany,self.direction,self.pinky.ghostpower)
        if self.inky.spawn and self.inky.dead:

            self.inky.x=312
            self.inky.y=338
            self.inky.speed = 2
            self.inky.img=self.ghost_images[2]
            self.inky.direction=2
            self.inky.dead=False
            self.inky.rect=Rect(self.inky.x,self.inky.y,self.tile_width,self.tile_height)
        if self.inky.dead:
            self.inky.speed=3
            self.inky.dead_move()
        else:
            self.inky.generalGhostMove()
        if self.inky.direction == 0 and self.inky.turns[0]:
            self.inky.x+=self.inky.speed
        if self.inky.direction == 1 and self.inky.turns[1]:
            self.inky.x-=self.inky.speed
        if self.inky.direction == 2 and self.inky.turns[2]:
            self.inky.y-=self.inky.speed
        if self.inky.direction == 3 and self.inky.turns[3]:
            self.inky.y+=self.inky.speed
        self.inky=Ghost(self.inky.x,self.inky.y,self.inky.speed,self.inky.img,self.inky.dead,self.inky.id,self.inky.direction,self.inky.box,self.inky.tile_width,self.inky.tile_height,self.inky.board,self.inky.valid_path,self.inky.w,self.inky.h,self.inky.pacmanx,self.inky.pacmany,self.direction,self.inky.ghostpower)
        if self.clyde.spawn and self.clyde.dead:

            self.clyde.x=312
            self.clyde.y=338
            self.clyde.speed = 2
            self.clyde.img=self.ghost_images[3]
            self.clyde.direction=2
            self.clyde.dead=False
            self.clyde.rect=Rect(self.clyde.x,self.clyde.y,self.tile_width,self.tile_height)
        elif self.clyde.spawn:
            self.clyde.direction=2
        elif self.clyde.dead:
            self.clyde.speed=3
            self.clyde.dead_move()
        else:
            self.clyde.generalGhostMove()
        if self.clyde.direction == 0 and self.clyde.turns[0]:
            self.clyde.x+=self.clyde.speed
        if self.clyde.direction == 1 and self.clyde.turns[1]:
            self.clyde.x-=self.clyde.speed
        if self.clyde.direction == 2 and self.clyde.turns[2]:
            self.clyde.y-=self.clyde.speed
        if self.clyde.direction == 3 and self.clyde.turns[3]:
            self.clyde.y+=self.clyde.speed
        self.clyde=Ghost(self.clyde.x,self.clyde.y,self.clyde.speed,self.clyde.img,self.clyde.dead,self.clyde.id,self.clyde.direction,self.clyde.box,self.clyde.tile_width,self.clyde.tile_height,self.clyde.board,self.clyde.valid_path,self.clyde.w,self.clyde.h,self.clyde.pacmanx,self.clyde.pacmany,self.direction,self.clyde.ghostpower)
        pass

    def distToGhost(self,ghost):
        return len(bfs(self.board,(self.centerx//self.tile_width,self.centery//self.tile_height),(ghost.centerx//self.tile_width,ghost.centery//self.tile_height)))


class Ghost():
    def __init__(self,ghostx,ghosty,speed,img,dead,id,direction,box,tile_width,tile_height,board,valid_path,width,height,pacmanx,pacmany,pacmandirection,power):
        self.x=ghostx
        self.y=ghosty
        self.centerx = self.x+12
        self.centery = self.y+11
        self.pacmanx=pacmanx
        self.pacmany=pacmany
        self.pacmandirection=pacmandirection
        self.tile_width=tile_width
        self.tile_height=tile_height
        self.board=board
        self.valid_path=valid_path
        self.w=width
        self.h=height
        self.id=id
        self.spawn = self.check_spawn()
        self.speed = speed
        self.img=img
        self.dead = dead
        self.box = box
        self.direction = direction
        self.rect = Rect(self.x,self.y,self.tile_width,self.tile_height)
        self.turns =self.check_collisions()
        self.ghostpower=power
        self.tilesFromPacman=0


    def check_collisions(self):
        if self.x < 0:
            self.x = self.w-76
        if self.x > self.w-75:
            self.x = 0
        self.turns = [False, False, False, False]
        if self.rect.x % self.tile_width == 0 and self.rect.y % self.tile_height == 0:
            up_path = self.board[((self.y)//self.tile_height)-1][(self.centerx//self.tile_width)]
            down_path = self.board[(self.y//self.tile_height)+1][(self.centerx//self.tile_width)]
            right_path = self.board[(self.centery//self.tile_height)][(self.x//self.tile_width)+1]
            left_path = self.board[(self.centery//self.tile_height)][((self.x)//self.tile_width)-1]
            if left_path in self.valid_path:
                self.turns[1] = True
            if right_path in self.valid_path:
                self.turns[0] = True
            if up_path in self.valid_path or up_path==9:
                self.turns[2] = True
            if down_path in self.valid_path or (down_path==9 and self.dead):
                self.turns[3] = True
        else:
            self.turns[self.direction]=True
            return self.turns
        return self.turns
    
    def check_spawn(self):
        if 338<=self.x<=364 and 312<=self.y<=336:
            self.ghostpower=False

            self.dead=False

            return True
        return False
    
    def move_blinky(self):
        if self.spawn:
            self.direction=2
            return self.direction
        if not(self.turns[self.direction]):
            path = bfs(boards,(self.centerx//self.tile_width,self.centery//self.tile_height),(self.pacmanx//self.tile_width,self.pacmany//self.tile_height))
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
            if self.y//self.tile_height==(self.y+23)//self.tile_height and self.x//self.tile_width ==(self.x+24)//self.tile_width:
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
    
    def move_pinky(self):
        if self.spawn:
            self.direction=2
            return self.direction
        validTarget = False
        buffer = 4
        while not(validTarget):
            if self.pacmandirection== 0:
                targetx = self.pacmanx//self.tile_width + buffer
                targety=self.pacmany//self.tile_height
            if self.pacmandirection == 1:
                targetx = self.pacmanx//self.tile_width -buffer
                targety=self.pacmany//self.tile_height
            if self.pacmandirection == 2:
                targetx = self.pacmanx//self.tile_width
                targety=self.pacmany//self.tile_height -buffer
            if self.pacmandirection == 3:
                targetx = self.pacmanx//self.tile_width
                targety=self.pacmany//self.tile_height +buffer
            if 0<=targetx<28 and 0<=targety<31 and boards[targety][targetx] in [0,7,8,9,'*']:
                validTarget = True
            else:
                buffer -=1
            path = bfs(boards,(self.centerx//self.tile_width,self.centery//self.tile_height),(targetx,targety))
        if len(path) > 1 and not(self.turns[self.direction]):
            if path[1][0] > path[0][0]:
                self.direction=0
            if path[1][0] < path[0][0]:
                self.direction=1
            if path[1][1] < path[0][1]:
                self.direction=2
            if path[1][1] > path[0][1]:
                self.direction=3
        else:
            if self.y//self.tile_height==(self.y+23)//self.tile_height and self.x//self.tile_width ==(self.x+24)//self.tile_width:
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
    
    def move_inky(self):
        if self.spawn:
            self.direction=2
            return self.direction
        if not self.turns[self.direction]:
            x_vector = 2*(self.pacmanx-self.centerx)
            y_vector = 2*(self.pacmany-self.centery)
            target_x=(x_vector+self.centerx)//self.tile_width
            target_y=(y_vector+self.centery)//self.tile_height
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
            path = bfs(boards,(self.centerx//self.tile_width,self.centery//self.tile_height),(target_x,target_y))
            if len(path) > 1 and not(self.turns[self.direction]):
                if path[1][0] > path[0][0]:
                    self.direction=0
                if path[1][0] < path[0][0]:
                    self.direction=1
                if path[1][1] < path[0][1]:
                    self.direction=2
                if path[1][1] > path[0][1]:
                    self.direction=3
                return self.direction
        if self.y//self.tile_height==(self.y+23)//self.tile_height and self.x//self.tile_width ==(self.x+24)//self.tile_width:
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

    
    def move_clyde(self):
        if self.spawn:
            self.direction=2
            return self.direction
        if not(self.turns[self.direction]):
            path = bfs(boards,(self.centerx//self.tile_width,self.centery//self.tile_height),(self.pacmanx//self.tile_width,self.pacmany//self.tile_height))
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
                path = bfs(boards,(self.centerx//self.tile_width,self.centery//self.tile_height),(1,29))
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
            if self.y//self.tile_height==(self.y+23)//self.tile_height and self.x//self.tile_width ==(self.x+24)//self.tile_width:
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
    
    def generalGhostMove(self):
        if self.spawn:
            self.direction = 2
            return self.direction
        if self.turns[self.direction]:
            self.blockreverse()
        if self.rect.x % self.tile_width == 0 and self.rect.y % self.tile_height == 0:
            num = random.randint(1,5)
            if num > 2 and not self.turns[self.direction]:
                return self.direction
            valid_directions = [index for index, value in enumerate(self.turns) if value]
            self.direction= random.sample(valid_directions,1)[0]
        return self.direction
        


    def blockreverse(self):
        if self.direction == 0:
            self.turns[1]=False
        if self.direction == 1:
            self.turns[0]=False
        if self.direction == 2:
            self.turns[3]=False
        if self.direction == 3:
            self.turns[2]=False
        
    
    def dead_move(self):
        if 340 <self.x< 365 and 286<self.y<290:
            return 3
        elif self.x//self.tile_width == 338//self.tile_width and self.y//self.tile_height == 312//self.tile_height:
            self.dead=False
            self.direction = 2
            self.y=312
            self.x=338
            self.box=True
            return 2
        else:
            path = bfs(boards,(self.centerx//self.tile_width,self.centery//self.tile_height),(338//self.tile_width,312//self.tile_height))
            if len(path) > 1:
                if self.y-5<=(self.y//self.tile_height)*self.tile_height<=self.y+5:
                    if path[1][0] > path[0][0]:
                        self.direction=0
                    if path[1][0] < path[0][0]:
                        self.direction=1
                if self.x-5<=(self.x//self.tile_width)*self.tile_width<=self.x+5:
                    if path[1][1] < path[0][1]:
                        self.direction=2
                    if path[1][1] > path[0][1]:
                        self.direction=3
        return self.direction
    

pac = pacmanNoGhost(training=False,framerate=60)
while True:
    pac.step(None)