"""
Uniform experience replay for semi-MDP transitions.

Stores (s, a, R, s', done, tau, mask_next).
tau and mask_next are required: the target uses gamma**tau and a masked max over s'.

TODO
[ ] fixed-capacity ring buffer (numpy arrays)
[ ] add(...), sample(batch_size) -> tensors, __len__
"""

import numpy as np
import torch


class ReplayBuffer:
    def __init__(self, capacity, obs_dim, n_actions, seed=0):
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.action = np.zeros(capacity, dtype=np.int64)
        self.reward = np.zeros(capacity, dtype=np.float32)
        self.done = np.zeros(capacity, dtype=np.bool_)
        self.tau = np.zeros(capacity, dtype=np.int64)
        self.next_mask = np.zeros((capacity, n_actions), dtype=np.bool_)
        self.pos = 0
        self.size = 0
        self.rng = np.random.default_rng(seed)

    def add(self, obs, action, reward, next_obs, done, tau, next_mask):
        self.obs[self.pos] = obs
        self.next_obs[self.pos] = next_obs
        self.action[self.pos] = action
        self.reward[self.pos] = reward
        self.done[self.pos] = done
        self.tau[self.pos] = tau
        self.next_mask[self.pos] = next_mask
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        idx = self.rng.integers(0, self.size, size=batch_size)
        return {
            "obs": torch.as_tensor(self.obs[idx]),
            "next_obs": torch.as_tensor(self.next_obs[idx]),
            "action": torch.as_tensor(self.action[idx]),
            "reward": torch.as_tensor(self.reward[idx]),
            "done": torch.as_tensor(self.done[idx]),
            "tau": torch.as_tensor(self.tau[idx]),
            "next_mask": torch.as_tensor(self.next_mask[idx]),
        }

    def __len__(self):
        return self.size
