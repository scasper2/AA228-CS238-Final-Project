"""
Tests for barista.policies.dqn.agent.DQNAgent (act and update).
Skipped when PyTorch is not installed.

Several tests replace the network weights by zeros and the last bias by known numbers, so that
Q(s, a) = bias[a] for every state. Then the learning target can be computed by hand.
"""
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402

from barista.env.cafe_env import CafeEnv  # noqa: E402
from barista.env.observation import encode, mask, obs_dim  # noqa: E402
from barista.policies.dqn.agent import DQNAgent  # noqa: E402
from barista.policies.dqn.replay_buffer import ReplayBuffer  # noqa: E402
from barista.utils.config import load_config  # noqa: E402

DEFAULT = Path(__file__).parents[1] / "configs" / "default.yaml"


@pytest.fixture
def cfg():
    return load_config(DEFAULT, {"dqn.target_update": 5})


def set_constant_q(net, values):
    """Make the network output `values` (one number per action) for every input."""
    for p in net.parameters():
        p.data.zero_()
    last = [m for m in net.modules() if isinstance(m, torch.nn.Linear)][-1]
    last.bias.data.copy_(torch.as_tensor(values, dtype=torch.float32))


def same_weights(a, b):
    return all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))


def make_batch(cfg, n, reward, done, tau, next_mask, action=0):
    dim, n_actions = obs_dim(cfg), cfg["derived"]["n_actions"]
    return {
        "obs": torch.zeros(n, dim), "next_obs": torch.zeros(n, dim),
        "action": torch.full((n,), action, dtype=torch.int64),
        "reward": torch.as_tensor(reward, dtype=torch.float32),
        "done": torch.as_tensor(done, dtype=torch.bool),
        "tau": torch.as_tensor(tau, dtype=torch.int64),
        "next_mask": torch.as_tensor(next_mask, dtype=torch.bool).reshape(n, n_actions),
    }


# ---------------------------------------------------------------- act
@pytest.mark.parametrize("eps", [0.0, 0.3, 1.0])
def test_act_only_returns_valid_actions(cfg, eps):
    env = CafeEnv(cfg)
    env.reset(1000)
    agent = DQNAgent(cfg, seed=1)
    for _ in range(300):
        if env.done():
            break
        action = agent.act(encode(env), mask(env), eps=eps)
        assert isinstance(action, int) and action in env.valid_actions()
        env.step(action)


def test_greedy_act_is_deterministic_and_respects_the_mask(cfg):
    agent = DQNAgent(cfg)
    n = cfg["derived"]["n_actions"]
    set_constant_q(agent.online, np.arange(n))                 # the last action looks best
    obs = np.zeros(obs_dim(cfg), dtype=np.float32)
    everything = np.ones(n, dtype=bool)
    assert agent.act(obs, everything) == n - 1
    restricted = np.zeros(n, dtype=bool)
    restricted[[0, 2]] = True
    assert all(agent.act(obs, restricted) == 2 for _ in range(20))


def test_exploration_tries_every_valid_action(cfg):
    agent = DQNAgent(cfg, seed=0)
    n = cfg["derived"]["n_actions"]
    valid = np.zeros(n, dtype=bool)
    valid[[1, 3, 4]] = True
    obs = np.zeros(obs_dim(cfg), dtype=np.float32)
    assert {agent.act(obs, valid, eps=1.0) for _ in range(200)} == {1, 3, 4}


# ---------------------------------------------------------------- target network
def test_target_starts_as_a_copy_and_is_a_separate_network(cfg):
    agent = DQNAgent(cfg)
    assert agent.target is not agent.online
    assert same_weights(agent.online, agent.target)


def test_target_is_synced_only_every_target_update_steps(cfg):
    agent = DQNAgent(cfg)
    n = cfg["derived"]["n_actions"]
    batch = make_batch(cfg, 4, reward=[1.0, -1.0, 0.5, 2.0], done=[True] * 4, tau=[1] * 4,
                       next_mask=np.ones((4, n), dtype=bool))
    for step in range(1, 5):                                    # steps 1..4: target must lag behind
        agent.update(batch)
        assert not same_weights(agent.online, agent.target), f"target was synced at step {step}"
    agent.update(batch)                                         # step 5 = target_update
    assert same_weights(agent.online, agent.target)


# ---------------------------------------------------------------- update
def test_update_returns_a_finite_float_and_learns(cfg):
    agent = DQNAgent(cfg)
    n = cfg["derived"]["n_actions"]
    torch.manual_seed(0)
    batch = make_batch(cfg, 16, reward=np.linspace(-1, 1, 16), done=[True] * 16, tau=[1] * 16,
                       next_mask=np.ones((16, n), dtype=bool))
    batch["obs"] = torch.randn(16, obs_dim(cfg))
    first = agent.update(batch)
    assert isinstance(first, float) and np.isfinite(first)
    for _ in range(500):
        last = agent.update(batch)
    assert last < 0.5 * first                                   # terminal targets are fixed, so the fit must improve


def test_target_uses_gamma_to_the_power_of_tau_and_stops_at_done(cfg):
    agent = DQNAgent(cfg)
    n = cfg["derived"]["n_actions"]
    set_constant_q(agent.online, np.zeros(n))                  # Q_online = 0 everywhere
    set_constant_q(agent.target, np.full(n, 10.0))             # Q_target = 10 everywhere
    reward, tau, done = [1.0, 1.0, 1.0], [1, 6, 6], [False, False, True]
    batch = make_batch(cfg, 3, reward=reward, done=done, tau=tau, next_mask=np.ones((3, n), dtype=bool))
    gamma = cfg["time"]["gamma"]
    y = torch.tensor([1.0 + gamma ** 1 * 10.0, 1.0 + gamma ** 6 * 10.0, 1.0])
    expected = F.smooth_l1_loss(torch.zeros(3), y).item()
    assert agent.update(batch) == pytest.approx(expected, rel=1e-5)


def test_target_only_considers_valid_next_actions(cfg):
    agent = DQNAgent(cfg)
    n = cfg["derived"]["n_actions"]
    set_constant_q(agent.online, np.arange(n))                 # online prefers the last action ...
    set_constant_q(agent.target, np.arange(n) * 10.0)          # ... which the target values at 10 * (n - 1)
    valid = np.zeros((1, n), dtype=bool)
    valid[0, [0, 2]] = True                                     # but only actions 0 and 2 are allowed next
    batch = make_batch(cfg, 1, reward=[0.0], done=[False], tau=[1], next_mask=valid, action=0)
    gamma = cfg["time"]["gamma"]
    y = torch.tensor([gamma * 20.0])                            # best valid action is 2 -> target value 20
    expected = F.smooth_l1_loss(torch.zeros(1), y).item()      # Q_online(s, a=0) = 0
    assert agent.update(batch) == pytest.approx(expected, rel=1e-5)


# ---------------------------------------------------------------- together with env and buffer
def test_collect_and_train_on_real_transitions(cfg):
    env = CafeEnv(cfg)
    agent = DQNAgent(cfg, seed=2)
    buf = ReplayBuffer(capacity=2000, obs_dim=obs_dim(cfg), n_actions=cfg["derived"]["n_actions"], seed=2)
    env.reset(1000)
    obs_now, mask_now = encode(env), mask(env)
    while not env.done() and len(buf) < 400:
        action = agent.act(obs_now, mask_now, eps=1.0)
        _, reward, done, info = env.step(action)
        obs_next, mask_next = encode(env), mask(env)
        buf.add(obs_now, action, reward, obs_next, done, info["tau"], mask_next)
        obs_now, mask_now = obs_next, mask_next
    assert len(buf) >= 100
    losses = [agent.update(buf.sample(32)) for _ in range(50)]
    assert all(np.isfinite(losses))
