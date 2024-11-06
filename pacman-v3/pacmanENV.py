import numpy as np
from gym import spaces
import gym
import pacmanGame

class PacmanENV(gym.Env):
    def __init__(self):
        super(PacmanENV, self).__init__()
        #action space
        self.action_space = spaces.Discrete(5)
        #observation space
        self.observation_space = spaces.Box(
            low=np.inf, high=np.inf, shape=(2+1+4*2+4),dtype=np.float32
        )
    def reset(self):
        self.game = pacmanGame()
        return self.get_state()
    def step(self,action):
        self.game.take_action(action)
        observation = self.get_state()
        reward = self.compute_reward()  # Replace with your reward computation
        done = self.check_done()  # Replace with your termination condition
        info = {}  # Additional info if needed
        return observation, reward, done, info
    def get_state(self):
        # Retrieve the state information
        player_pos = (self.game.playerx,self.game.playery)  # Replace with your game method
        player_dir = self.game.direction  # Replace with your game method
        ghost_positions = [(self.game.blinkyx,self.game.blinkyy),(self.game.pinkyx,self.game.pinkyy),(self.game.inkyx,self.game.inkyy),(self.game.clydex,self.game.clydey)]  # Replace with your game method
        ghost_directions = [self.game.get_ghost_directions()]  # Replace with your game method

        # Flatten the state vector
        state = np.concatenate([
            np.array(player_pos),  # Player position (2 values)
            np.array([player_dir]),  # Player direction (1 value)
            np.array(ghost_positions).flatten(),  # Ghost positions (4*2 values for 4 ghosts)
            np.array(ghost_directions)  # Ghost directions (4 values for 4 ghosts)
        ])
        return state

    def render(self, mode='human'):
        # Render the game screen
        self.game.render()  # Replace with your game rendering logic