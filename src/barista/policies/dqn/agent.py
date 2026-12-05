"""
Semi-MDP Double DQN with action masking (Mnih et al. 2015; van Hasselt et al. 2016).

Training loop (scripts/train_dqn.py):
    a  = random valid action w.p. eps, else masked argmax Q_online(s)
    s', R, done, info = env.step(a);  store (s, a, R, s', done, info["tau"], mask(s'))
    a* = masked argmax Q_online(s')
    y  = R + (1 - done) * gamma**tau * Q_target(s')[a*]          # gamma**tau, not gamma
    loss = Huber(Q_online(s)[a], y), gradient norm clipped at 10
    every target_update gradient steps: Q_target <- Q_online
    eps decays linearly 1.0 -> 0.05 over the first 30% of training
"""

import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path

from barista.policies.dqn.network import QNetwork, masked_argmax
from barista.env.observation import encode, mask, obs_dim
from barista.policies.base import Policy


class DQNAgent:
    def __init__(self, config, seed=0):
        d = config["dqn"]
        self.gamma = config["time"]["gamma"]
        self.target_update = d["target_update"]
        self.online = QNetwork(
            obs_dim(config), config["derived"]["n_actions"], d["hidden"]
        )
        self.target = QNetwork(
            obs_dim(config), config["derived"]["n_actions"], d["hidden"]
        )
        self.target.load_state_dict(self.online.state_dict())
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=d["lr"])
        self.rng = np.random.default_rng(seed)
        self.updates = 0

    def act(self, obs, mask, eps=0.0):
        """One action for one state. obs: np.ndarray (obs_dim,), mask: np.ndarray bool (n_actions,)."""
        if eps > self.rng.uniform():
            return int(self.rng.choice(np.flatnonzero(mask)))
        else:
            with torch.no_grad():
                q = self.online(torch.as_tensor(obs).unsqueeze(0))
                return int(masked_argmax(q, torch.as_tensor(mask).unsqueeze(0)))

    def update(self, batch):
        """One gradient step on a batch from the replay buffer. Returns the loss as a float."""
        q = self.online(batch["obs"]).gather(1, batch["action"].unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            best = masked_argmax(self.online(batch["next_obs"]), batch["next_mask"])
            q_next = (
                self.target(batch["next_obs"]).gather(1, best.unsqueeze(1)).squeeze(1)
            )
            discount = self.gamma ** batch["tau"].float()
            y = batch["reward"] + (~batch["done"]).float() * discount * q_next
        loss = F.smooth_l1_loss(q, y)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.optimizer.step()
        self.updates += 1
        if self.updates % self.target_update == 0:
            self.target.load_state_dict(self.online.state_dict())
        return loss.item()

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"online": self.online.state_dict(), "updates": self.updates}, path)

    def load(self, path):
        state = torch.load(path)
        self.online.load_state_dict(state["online"])
        self.target.load_state_dict(state["online"])
        self.updates = state["updates"]


class DQNPolicy(Policy):
    """Trained DQN agent as a policy for the evaluation runner: always greedy, no exploration."""

    name = "dqn"

    def __init__(self, config):
        super().__init__(config)
        self.agent = DQNAgent(config)
        path = Path(config["dqn"]["checkpoint"])
        if not path.exists():
            raise FileNotFoundError("File not found, look in scripts/train_dqn.py")
        else:
            self.agent.load(path)

    def act(self, env):
        return self.agent.act(encode(env), mask(env), eps=0.0)
