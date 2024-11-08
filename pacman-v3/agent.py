import torch
import random
import numpy as np
from collections import deque
from pacmanv6 import pacman,Ghost
from model import Linear_QNet, QTrainer
import helper
import math

MAX_MEMORY = 100_000
BATCH_SIZE = 1000
LR = 0.001

class Agent:

    def __init__(self):
        self.n_games = 0
        self.epsilon = .99 # randomness
        self.gamma = 0.9 # discount rate
        self.memory = deque(maxlen=MAX_MEMORY) # popleft()
        self.model = Linear_QNet(13, 256, 5)
        self.trainer = QTrainer(self.model, lr=LR, gamma=self.gamma)


    def get_state(self, game):
        valid_moves = game.check_position(game.x,game.y)
        blinkydist = math.dist((game.blinky.x,game.blinky.y),(game.x,game.y))
        pinkydist =math.dist((game.pinky.x,game.pinky.y),(game.x,game.y))
        inkydist = math.dist((game.inky.x,game.inky.y),(game.x,game.y))
        clydedist = math.dist((game.clyde.x,game.clyde.y),(game.x,game.y))

        state = [
            game.x,
            game.y,

            # Move direction
            game.direction,
            #add state component for pellet eating understanding
            game.pelletScore(game.centerx,game.centery),
            #state for power pellet
            game.powerPellet(game.centerx,game.centery),
            #state for closest ghost proximity
            0 if blinkydist<=game.tile_width else blinkydist,
            0 if pinkydist<=game.tile_width else pinkydist,
            0 if inkydist<=game.tile_width else inkydist,
            0 if clydedist<=game.tile_width else clydedist,

            1 if valid_moves[0] else 0,
            1 if valid_moves[1] else 0,
            1 if valid_moves[2] else 0,
            1 if valid_moves[3] else 0,
            ]

        return np.array(state,dtype=int)

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done)) # popleft if MAX_MEMORY is reached

    def train_long_memory(self):
        if len(self.memory) > BATCH_SIZE:
            mini_sample = random.sample(self.memory, BATCH_SIZE) # list of tuples
        else:
            mini_sample = self.memory

        states, actions, rewards, next_states, dones = zip(*mini_sample)
        self.trainer.train_step(states, actions, rewards, next_states, dones)
        #for state, action, reward, nexrt_state, done in mini_sample:
        #    self.trainer.train_step(state, action, reward, next_state, done)

    def train_short_memory(self, state, action, reward, next_state, done):
        self.trainer.train_step(state, action, reward, next_state, done)

    def get_action(self, state):
        # random moves: tradeoff exploration / exploitation
        if self.n_games==0:
            self.epsilon=95
        else:
            self.epsilon*=.995
        if self.epsilon <=20:
            self.epsilon=20

        final_move = [0,0,0,0,0]
        if random.randint(0, 100) <= self.epsilon:
            move = random.randint(0, 4)
            final_move[move] = 1
        else:
            state0 = torch.tensor(state, dtype=torch.float)
            prediction = self.model(state0)
            move = torch.argmax(prediction).item()
            final_move[move] = 1
        return final_move
    
    def get_predictedaction(self,state):
        predicted_move=[0,0,0,0,0]
        state0 = torch.tensor(state, dtype=torch.float)
        prediction = self.model(state0)
        move = torch.argmax(prediction).item()
        predicted_move[move] = 1
        return predicted_move
    
    def testing(self,game):
        total=0
        done = False
        highscore=0
        for _ in range(5):
            game.reset()
            while not done:
                # get old state
                old_state = self.get_state(game)

                # get move
                predicted_move = self.get_predictedaction(old_state)
                reward, done, score = game.play_step(predicted_move)
                if done:
                    game.reset()
                    total+=score
                    if score > highscore:
                        highscore=score
                    break
        avgscore=total/5
        print(f"5 Game Test: High Score {highscore} Avg Score {avgscore}")




def train():
    plot_scores = []
    plot_mean_scores = []
    total_score = 0
    totalreward=0
    record = 0
    agent = Agent()
    game = pacman(render=False)
    while True:
        # get old state
        state_old = agent.get_state(game)

        # get move
        final_move = agent.get_action(state_old)

        # perform move and get new state
        reward, done, score = game.play_step(final_move)
        state_new = agent.get_state(game)
        totalreward+=reward
        # train short memory
        agent.train_short_memory(state_old, final_move, reward, state_new, done)

        # remember
        agent.remember(state_old, final_move, reward, state_new, done)

        if done:
            # train long memory, plot result
            game.reset()
            agent.n_games += 1
            agent.train_long_memory()

            if score > record:
                record = score
                agent.model.save()

            print('Game', agent.n_games, 'Score', score, 'Record:', record,'Total Reward',totalreward)
            totalreward=0

            plot_scores.append(score)
            total_score += score
            mean_score = total_score / agent.n_games
            plot_mean_scores.append(mean_score)
            if agent.n_games % 100 == 0:
                agent.testing(game)


if __name__ == '__main__':
    train()