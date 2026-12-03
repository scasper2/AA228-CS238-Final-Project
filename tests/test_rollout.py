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


# ---------------------------------------------------------------- ablations: rollout_shot / rollout_order
TWO = Path(__file__).parents[1] / "configs" / "two_machines.yaml"
ABLATIONS = {"rollout_shot": "shot", "rollout_order": "order"}


@pytest.fixture(scope="module")
def two():
    """Two coffee machines, short shift, small budget, a test that is easy to pass (so deviations happen)."""
    return load_config(TWO, {**SMALL, "rollout.z": 1.0})


def kind(env, action):
    if action == env.WAIT:
        return "wait"
    return "shot" if action == env.PRE_SHOT else "order"


def deviations(cfg, name, seed):
    """Play one shift; return the kinds of all actions that differ from the base rule's choice."""
    env = CafeEnv(cfg)
    env.reset(seed)
    policy = make_policy(name, cfg)
    policy.reset()
    out = []
    while not env.done():
        action, base = policy.act(env), policy.base.act(env)
        assert action in env.valid_actions()
        if action != base:
            out.append(kind(env, action))
        env.step(action)
    return out


@pytest.mark.parametrize("name", ABLATIONS)
def test_ablations_are_registered(two, name):
    policy = make_policy(name, two)
    assert isinstance(policy, RolloutPolicy) and policy.name == name and policy.deviate == ABLATIONS[name]
    assert make_policy("rollout", two).deviate == "all"


@pytest.mark.parametrize("name", ABLATIONS)
def test_an_ablation_only_deviates_in_its_own_way(two, name):
    found = []
    for seed in (1000, 1001, 1002):
        found += deviations(two, name, seed)
    assert found, "no deviation at all: the test would be empty"
    assert set(found) == {ABLATIONS[name]}


def test_the_full_rollout_uses_both_kinds_of_deviation(two):
    found = []
    for seed in (1000, 1001, 1002):
        found += deviations(two, "rollout", seed)
    assert {"shot", "order"} <= set(found)


@pytest.mark.parametrize("name", ABLATIONS)
def test_ablations_equal_the_base_policy_with_an_impossible_threshold(name):
    strict = load_config(TWO, {**SMALL, "rollout.z": 1e12})
    rollout = run_episode(CafeEnv(strict), make_policy(name, strict), 1003)
    base = run_episode(CafeEnv(strict), make_policy(strict["rollout"]["base"], strict), 1003)
    assert rollout == base


@pytest.mark.parametrize("name", ABLATIONS)
def test_ablations_are_reproducible(two, name):
    assert run_episode(CafeEnv(two), make_policy(name, two), 1002) == run_episode(CafeEnv(two), make_policy(name, two), 1002)


def test_may_deviate_sorts_the_actions(two):
    env = CafeEnv(two)
    env.reset(1000)
    full, shot, order = (make_policy(n, two) for n in ("rollout", "rollout_shot", "rollout_order"))
    for action in range(env.n_actions):
        assert full.may_deviate(env, action)
        assert shot.may_deviate(env, action) == (action == env.PRE_SHOT)
        assert order.may_deviate(env, action) == (action < env.N_MAX)


def test_no_candidate_means_base_action_and_no_random_numbers_used(two):
    # Shot shelf spoken for, so pre_shot is not valid: the shot-only rollout has nothing to compare.
    env = CafeEnv(two)
    env.reset(1000)
    env.arrivals = {}
    while env.PRE_SHOT in env.valid_actions():
        env.step(env.PRE_SHOT)
    while len(env.valid_actions()) < 2 and not env.done():       # wait for a real decision without a shot option
        env.step(env.WAIT)
    policy = make_policy("rollout_shot", two)
    policy.reset()
    before = policy.rng.bit_generator.state
    if env.PRE_SHOT not in env.valid_actions():
        assert policy.act(env) == policy.base.act(env)
        assert policy.rng.bit_generator.state == before
