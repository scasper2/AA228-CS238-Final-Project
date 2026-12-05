"""
Tests for barista.policies.mcts.MCTSPolicy (open-loop UCT).

They check the mechanics with a tiny search budget, not the quality of the plan: valid actions,
reproducibility, no side effects on the real env, and no knowledge of the real future.
"""

from pathlib import Path

import pytest

from barista.env.cafe_env import CafeEnv
from barista.evaluation.runner import run_episode
from barista.policies.base import make_policy
from barista.policies.mcts import MCTSPolicy
from barista.utils.config import load_config

DEFAULT = Path(__file__).parents[1] / "configs" / "default.yaml"
SMALL = {
    "time.episode_minutes": 10,
    "demand.rush_window_min": [3, 7],
    "mcts.n_iter": 12,
    "mcts.horizon_ticks": 8,
}


@pytest.fixture(scope="module")
def cfg():
    return load_config(DEFAULT, SMALL)


def env_with_first_customer(cfg, seed=1000):
    env = CafeEnv(cfg)
    env.reset(seed)
    while not env.orders:
        env.step(env.WAIT)
    return env


def snapshot(env):
    return (
        env.t,
        env.arm_free_at,
        repr(env.orders),
        repr(env.dispensers),
        list(env.buffer.created),
        dict(env.arrivals),
        list(env.events),
    )


def test_mcts_is_registered(cfg):
    policy = make_policy("mcts", cfg)
    assert isinstance(policy, MCTSPolicy) and policy.name == "mcts"
    assert policy.n_iter == 12 and policy.horizon == 8


def test_mcts_plays_a_whole_shift_with_valid_actions(cfg):
    env = CafeEnv(cfg)
    env.reset(1001)
    policy = make_policy("mcts", cfg)
    policy.reset()
    while not env.done():
        action = policy.act(env)
        assert isinstance(action, int) and action in env.valid_actions()
        env.step(action)
    assert not env.orders and env.t < env.T_LIMIT


def test_planning_does_not_touch_the_real_env(cfg):
    env = env_with_first_customer(cfg)
    before = snapshot(env)
    policy = make_policy("mcts", cfg)
    policy.reset()
    policy.act(env)
    assert snapshot(env) == before


def test_mcts_is_reproducible(cfg):
    first = run_episode(CafeEnv(cfg), make_policy("mcts", cfg), 1002)
    second = run_episode(CafeEnv(cfg), make_policy("mcts", cfg), 1002)
    assert first == second


def test_mcts_does_not_know_the_real_future(cfg):
    # same present, different real future: the plan must be identical
    env = env_with_first_customer(cfg)
    other = env.clone()
    other.reseed(987654)
    assert env.arrivals != other.arrivals
    a, b = make_policy("mcts", cfg), make_policy("mcts", cfg)
    a.reset()
    b.reset()
    assert a.act(env) == b.act(other)


def test_single_valid_action_is_returned(cfg):
    env = env_with_first_customer(cfg)
    env.arm_free_at = env.t + 5  # arm busy: only WAIT is valid
    assert env.valid_actions() == [env.WAIT]
    policy = make_policy("mcts", cfg)
    policy.reset()
    assert policy.act(env) == env.WAIT
