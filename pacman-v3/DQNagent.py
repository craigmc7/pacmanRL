import random
from QNet import QNetwork
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from collections import deque
from pacmanv6 import pacman
import numpy as np
from helper import plot

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class DQNAgent:
    def __init__(self, state_size, action_size, device, epsilon=1.0, epsilon_min=0.01, epsilon_decay=0.995, learning_rate=0.001, gamma=0.99, batch_size=64, buffer_size=100000):
        self.device=device
        self.state_size = state_size
        self.action_size = action_size
        self.epsilon = epsilon  # Exploration rate
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.gamma = gamma  # Discount factor
        self.batch_size = batch_size
        self.buffer = ReplayBuffer(buffer_size)
        
        # Initialize Q-networks
        self.q_network = QNetwork(state_size, action_size).to(self.device)
        self.target_network = QNetwork(state_size, action_size).to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())  # Initially, target and Q-networks are the same
        
        # Optimizer
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)
    
    def act(self, state):
        if random.random() <= self.epsilon:  # Exploration
            return random.choice(range(self.action_size))
        else:  # Exploitation
            with torch.no_grad():
                state = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)
                q_values = self.q_network(state)
                return torch.argmax(q_values).item()
    
    def remember(self, state, action, reward, next_state, done):
        self.buffer.add((state, action, reward, next_state, done))
    
    def replay(self):
        if self.buffer.size() < self.batch_size:
            return
        
        # Sample a mini-batch from the buffer
        batch = self.buffer.sample(self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        valid_states = [state for state in states if isinstance(state, np.ndarray)]
        valid_next_states = [state for state in next_states if isinstance(state, np.ndarray)]

        if len(valid_states) <32:
            return
        
        if len(valid_next_states)<32:
            return
        
        states = torch.tensor(valid_states, dtype=torch.float32).to(self.device)
        next_states = torch.tensor(valid_next_states, dtype=torch.float32).to(self.device)
        actions = torch.tensor(actions, dtype=torch.long).to(self.device)
        rewards = torch.tensor(rewards, dtype=torch.float32).to(self.device)
        dones = torch.tensor(dones, dtype=torch.float32).to(self.device)
        
        # Get Q-values from the Q-network for the current states
        q_values = self.q_network(states)
        
        # Get the Q-values for the actions taken
        q_value = q_values.gather(1, actions.unsqueeze(1))
        
        # Get the max Q-value for the next states (from the target network)
        with torch.no_grad():
            target_q_values = self.target_network(next_states)
            max_next_q_values = target_q_values.max(1)[0]
        
        # Calculate the target Q-values
        target = rewards + (self.gamma * max_next_q_values * (1 - dones))
        
        # Loss function: Mean squared error between predicted Q-values and target Q-values
        loss = nn.MSELoss()(q_value.squeeze(1), target)
        
        # Backpropagation
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # Update target network with Q-network's weights periodically
        return loss.item()
    
    def update_target_network(self):
        self.target_network.load_state_dict(self.q_network.state_dict())

class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)
    
    def add(self, experience):
        self.buffer.append(experience)
    
    def sample(self, batch_size):
        return random.sample(self.buffer, batch_size)
    
    def size(self):
        return len(self.buffer)


env = pacman()
agent = DQNAgent(state_size=17, action_size=5,device=device)  # state_size = PacMan + ghosts + power state
scores=[]
avg_scores=[]
episodes = 1000
batch_size = 32
highscore=0
for e in range(episodes):
    if e %50 == 0:
        env.render=True
    else:
        env.render=False
    env.render=False
    totalreward=0
    env.reset()
    done = False
    while not done:
        state = env.get_state()
        action = agent.act(state)
        next_state = env.get_state()
        reward, done, score = env.play_step(action)
        agent.remember(state, action, reward, next_state, done)
        state = next_state
        loss = agent.replay()
        totalreward+=reward
    if score>highscore:
        highscore=0
        highscore+=score
    scores.append(score)
    total=sum(scores)
    avg_scores.append(total/(e+1))
    agent.q_network.save()
    print(f"Episode {e+1}/{episodes} finished. Score {score} Reward {totalreward} High Score {highscore} Loss {loss} Epsilon {agent.epsilon}")
    agent.epsilon=max(agent.epsilon_min,agent.epsilon*agent.epsilon_decay)
    plot(scores,avg_scores)