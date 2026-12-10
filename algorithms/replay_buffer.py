import random
from collections import deque


class ReplayBuffer:
    def __init__(self, capacity, n_agents):
        self.capacity = capacity
        self.n_agents = n_agents
        self.buffer = deque(maxlen=capacity)

    def push(self, obs, actions, reward, next_obs, done):
        # obs / next_obs: list of K dict；actions: list of K np.ndarray(4,)
        self.buffer.append((obs, actions, reward, next_obs, done))

    def sample(self, batch_size):
        return random.sample(self.buffer, batch_size)

    def __len__(self):
        return len(self.buffer)