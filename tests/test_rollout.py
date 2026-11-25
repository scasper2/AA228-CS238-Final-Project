"""
Tests for barista.policies.rollout.RolloutPolicy (scenario rollout on top of a base policy).

Checked with a tiny budget: valid actions, reproducibility, no side effects on the real env, no
knowledge of the real future, and the safety property that an infinitely strict test (huge z)
turns the rollout into its base policy.
"""
from pathlib import Path

import pytest

from barista.env.cafe_env import CafeEnv
from barista.evaluation.runner import run_episode
from barista.policies.base import make_policy
from barista.policies.rollout import RolloutPolicy
from barista.utils.config import load_config

DEFAULT = Path(__file__).parents[1] / "configs" / "default.yaml"
SMALL = {"time.episode_minutes": 10, "demand.rush_window_min": [3, 7],
         "rollout.scenarios": 4, "rollout.horizon_ticks": 12}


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
    return (env.t, env.arm_free_at, repr(env.orders), repr(env.dispensers), list(env.buffer.created),
            dict(env.arrivals), list(env.events))


def test_rollout_is_registered(cfg):
    policy = make_policy("rollout", cfg)
    assert isinstance(policy, RolloutPolicy) and policy.name == "rollout"
    assert policy.K == 4 and policy.horizon == 12 and policy.base.name == cfg["rollout"]["base"]


def test_rollout_plays_a_whole_shift_with_valid_actions(cfg):
    env = CafeEnv(cfg)
    env.reset(1001)
    policy = make_policy("rollout", cfg)
    policy.reset()
    while not env.done():
        action = policy.act(env)
        assert action in env.valid_actions()
        env.step(action)
    assert not env.orders and env.t < env.T_LIMIT


def test_planning_does_not_touch_the_real_env(cfg):
    env = env_with_first_customer(cfg)
    before = snapshot(env)
    policy = make_policy("rollout", cfg)
    policy.reset()
    policy.act(env)
    assert snapshot(env) == before


def test_rollout_is_reproducible(cfg):
    first = run_episode(CafeEnv(cfg), make_policy("rollout", cfg), 1002)
    second = run_episode(CafeEnv(cfg), make_policy("rollout", cfg), 1002)
    assert first == second


def test_rollout_does_not_know_the_real_future(cfg):
    env = env_with_first_customer(cfg)
    other = env.clone()
    other.reseed(987654)                         # same present, different real future
    assert env.arrivals != other.arrivals
    a, b = make_policy("rollout", cfg), make_policy("rollout", cfg)
    a.reset()
    b.reset()
    assert a.act(env) == b.act(other)


def test_single_valid_action_is_returned(cfg):
    env = env_with_first_customer(cfg)
    env.arm_free_at = env.t + 5                  # arm busy: only WAIT is valid
    policy = make_policy("rollout", cfg)
    policy.reset()
    assert policy.act(env) == env.WAIT


def test_with_an_impossible_threshold_the_rollout_equals_its_base_policy():
    strict = load_config(DEFAULT, {**SMALL, "rollout.z": 1e12})
    rollout = run_episode(CafeEnv(strict), make_policy("rollout", strict), 1003)
    base = run_episode(CafeEnv(strict), make_policy(strict["rollout"]["base"], strict), 1003)
    assert rollout == base


def test_value_uses_the_same_future_for_the_same_seed(cfg):
    env = env_with_first_customer(cfg)
    policy = make_policy("rollout", cfg)
    policy.reset()
    action = env.valid_actions()[0]
    assert policy.value(env, action, 123) == policy.value(env, action, 123)
