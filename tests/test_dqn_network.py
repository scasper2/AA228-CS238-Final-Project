"""
Tests for barista.policies.dqn.network: the Q-network and the masked argmax.
Skipped when PyTorch is not installed.
"""
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from barista.env.cafe_env import CafeEnv  # noqa: E402
from barista.env.observation import encode, mask, obs_dim  # noqa: E402
from barista.policies.dqn.network import QNetwork, masked_argmax  # noqa: E402
from barista.utils.config import load_config  # noqa: E402

DEFAULT = Path(__file__).parents[1] / "configs" / "default.yaml"


# ---------------------------------------------------------------- QNetwork
def test_output_shape():
    net = QNetwork(67, 8)
    assert net(torch.zeros(5, 67)).shape == (5, 8)
    assert net(torch.zeros(1, 67)).shape == (1, 8)


@pytest.mark.parametrize("hidden", [(64,), (128, 128), (32, 16, 8)])
def test_hidden_layers_follow_the_argument(hidden):
    net = QNetwork(10, 3, hidden=hidden)
    assert net(torch.zeros(4, 10)).shape == (4, 3)
    sizes = [m.out_features for m in net.modules() if isinstance(m, torch.nn.Linear)]
    assert sizes == list(hidden) + [3]


def test_q_values_can_be_negative():
    # no ReLU / softmax on the output: with random inputs some Q-values must be below zero
    torch.manual_seed(0)
    out = QNetwork(20, 6)(torch.randn(200, 20))
    assert (out < 0).any() and (out > 0).any()


def test_same_seed_gives_the_same_network():
    torch.manual_seed(1)
    a = QNetwork(12, 4)
    torch.manual_seed(1)
    b = QNetwork(12, 4)
    x = torch.randn(3, 12)
    assert torch.equal(a(x), b(x))


def test_gradients_reach_every_parameter():
    net = QNetwork(12, 4)
    net(torch.randn(8, 12)).sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())


def test_network_fits_the_env():
    cfg = load_config(DEFAULT)
    env = CafeEnv(cfg)
    env.reset(1000)
    net = QNetwork(obs_dim(cfg), cfg["derived"]["n_actions"], hidden=cfg["dqn"]["hidden"])
    q = net(torch.as_tensor(encode(env)).unsqueeze(0))
    assert q.shape == (1, env.n_actions)
    action = int(masked_argmax(q, torch.as_tensor(mask(env)).unsqueeze(0)))
    assert action in env.valid_actions()


# ---------------------------------------------------------------- masked_argmax
def test_masked_argmax_ignores_invalid_actions():
    q = torch.tensor([[1.0, 9.0, 3.0], [5.0, 2.0, 4.0]])
    valid = torch.tensor([[True, False, True], [False, True, True]])
    assert masked_argmax(q, valid).tolist() == [2, 2]


def test_masked_argmax_with_everything_valid_is_a_plain_argmax():
    q = torch.tensor([[1.0, 9.0, 3.0], [5.0, 2.0, 4.0]])
    assert masked_argmax(q, torch.ones_like(q, dtype=torch.bool)).tolist() == [1, 0]


def test_masked_argmax_works_with_negative_q_values():
    q = torch.tensor([[-5.0, -1.0, -3.0]])
    valid = torch.tensor([[True, False, True]])
    assert masked_argmax(q, valid).tolist() == [2]          # -3 beats -5; the invalid -1 is ignored


def test_masked_argmax_does_not_change_its_input():
    q = torch.tensor([[1.0, 9.0, 3.0]])
    before = q.clone()
    masked_argmax(q, torch.tensor([[True, False, True]]))
    assert torch.equal(q, before)
