"""
Q-network.

TODO
[ ] MLP: obs_dim -> 128 -> 128 -> n_actions (ReLU), PyTorch
[ ] masked_argmax(q, mask): set invalid entries to -inf before argmax
"""

import torch
import torch.nn as nn


class QNetwork(nn.Module):
    """MLP: observation -> one Q-value per action."""

    def __init__(self, obs_dim, n_actions, hidden=(128, 128)):
        super().__init__()
        layers = []
        prev = obs_dim
        for h in hidden:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            prev = h
        layers.append(nn.Linear(prev, n_actions))
        self.net = nn.Sequential(*layers)

    def forward(self, obs):
        return self.net(obs)


def masked_argmax(q, mask):
    """Index of the best VALID action in every row. q: (batch, n_actions), mask: same shape, bool."""
    return q.masked_fill(~mask, float("-inf")).argmax(dim=1)
