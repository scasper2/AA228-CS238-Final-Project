"""
Tests for the baseline policies in barista.policies.heuristics.

They check behaviour, not scores: every policy must be constructible through make_policy, must
only return valid actions, and must pull shots exactly when its rule says so.
"""
from pathlib import Path

import pytest

from barista.env.cafe_env import CafeEnv
from barista.env.recipes import DISPENSER
from barista.evaluation.runner import run_episode
from barista.policies import heuristics as H
from barista.policies.base import make_policy
from barista.utils.config import load_config

DEFAULT = Path(__file__).parents[1] / "configs" / "default.yaml"
SHORT = {"time.episode_minutes": 20, "demand.rush_window_min": [8, 14]}
NAMES = ["random", "fifo", "gcmu", "shotqueue", "alwaysk", "rushk"]


@pytest.fixture(scope="module")
def cfg():
    return load_config(DEFAULT, SHORT)


def fresh_env(cfg, seed=1000):
    env = CafeEnv(cfg)
    env.reset(seed)
    return env


def env_with_first_customer(cfg, seed=1000):
    """Wait (without pulling shots) until the first customer stands in the queue."""
    env = fresh_env(cfg, seed)
    while not env.orders:
        env.step(env.WAIT)
    return env


def play(cfg, name, seed):
    """Run one episode and record every (tick, action, shots in pipeline before the action)."""
    env = fresh_env(cfg, seed)
    policy = make_policy(name, cfg)
    policy.reset()
    log = []
    while not env.done():
        action = policy.act(env)
        assert action in env.valid_actions(), f"{name} chose invalid action {action} at t={env.t}"
        log.append((env.t, action, H.shots_in_pipeline(env)))
        env.step(action)
    return env, log


# ---------------------------------------------------------------- registry and validity
@pytest.mark.parametrize("name", NAMES)
def test_policy_is_registered_and_has_its_name(cfg, name):
    assert make_policy(name, cfg).name == name


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("seed", [1000, 1001, 1002])
def test_policy_only_chooses_valid_actions_and_finishes(cfg, name, seed):
    env, log = play(cfg, name, seed)
    assert env.done() and not env.orders          # everybody was served
    assert env.t < env.T_LIMIT                    # and the shift did not run into the safety cap


@pytest.mark.parametrize("name", NAMES)
def test_policy_is_reproducible(cfg, name):
    runs = [run_episode(CafeEnv(cfg), make_policy(name, cfg), 1003) for _ in range(2)]
    assert runs[0] == runs[1]


# ---------------------------------------------------------------- helpers
def test_waiting_count_and_pipeline_on_an_empty_cafe(cfg):
    env = fresh_env(cfg)
    env.orders.clear()                            # in case a customer arrives at tick 0
    assert H.waiting_count(env) == 0
    assert H.shots_in_pipeline(env) == 0


def test_pipeline_counts_the_brewing_shot_and_the_shelf(cfg):
    env = fresh_env(cfg)
    env.orders.clear()
    env.dispensers[DISPENSER["COFFEE"]].occupant = "SHOT"
    assert H.shots_in_pipeline(env) == 1          # brewing
    env.buffer.add(env.t)
    assert H.shots_in_pipeline(env) == 2          # brewing + one on the shelf
    env.dispensers[DISPENSER["COFFEE"]].occupant = None
    env.buffer.add(env.t)
    assert H.shots_in_pipeline(env) == 2          # two on the shelf, machine idle


def test_waiting_count_ignores_cups_in_dispensers(cfg):
    env = env_with_first_customer(cfg)
    assert H.waiting_count(env) == len(env.orders)
    env.step(0)                                   # put the first cup into the coffee machine
    assert H.waiting_count(env) == sum(o.location is None for o in env.orders)
    assert any(o.location == "COFFEE" for o in env.orders)


# ---------------------------------------------------------------- dispatch rules without shots
@pytest.mark.parametrize("name", ["fifo", "gcmu"])
def test_dispatch_rules_never_pull_shots(cfg, name):
    env, log = play(cfg, name, 1001)
    assert all(action != env.PRE_SHOT for _, action, _ in log)


def test_fifo_takes_the_oldest_order_that_can_move(cfg):
    env = fresh_env(cfg, 1002)
    policy = H.FIFO(cfg)
    while not env.done():
        action = policy.act(env)
        movable = [a for a in env.valid_actions() if a < env.N_MAX]
        assert action == (min(movable) if movable else env.WAIT)
        env.step(action)


# ---------------------------------------------------------------- rules that pull shots
def test_shotqueue_pulls_a_shot_as_soon_as_someone_waits(cfg):
    env = env_with_first_customer(cfg)
    policy = H.ShotQueue(cfg)
    assert policy.act(env) == env.PRE_SHOT
    env.step(env.PRE_SHOT)
    assert H.shots_in_pipeline(env) >= 1


def test_shotqueue_never_pulls_more_shots_than_people_waiting(cfg):
    env, log = play(cfg, "shotqueue", 1001)
    replay = fresh_env(cfg, 1001)
    for _, action, pipeline in log:
        if action == replay.PRE_SHOT:
            assert H.waiting_count(replay) > pipeline
        replay.step(action)


def test_alwaysk_stocks_up_when_idle_but_works_first(cfg):
    env = fresh_env(cfg)
    env.orders.clear()
    assert H.AlwaysK(cfg).act(env) == env.PRE_SHOT         # nothing to do: pull a shot
    busy = env_with_first_customer(cfg)
    assert H.AlwaysK(cfg).act(busy) == 0                    # a customer waits: serve first


def test_alwaysk_never_holds_more_than_k_shots(cfg):
    env, log = play(cfg, "alwaysk", 1002)
    pulls = [pipeline for _, action, pipeline in log if action == env.PRE_SHOT]
    assert pulls, "AlwaysK should pull shots during a shift"
    assert all(pipeline < H.AlwaysK.k for pipeline in pulls)


def test_rushk_only_pulls_shots_around_the_rush(cfg):
    r0, r1 = cfg["derived"]["rush_ticks"]
    env, log = play(cfg, "rushk", 1002)
    pulls = [t for t, action, _ in log if action == env.PRE_SHOT]
    assert pulls, "RushK should pull shots around the rush"
    assert all(r0 - H.RushK.lead_ticks <= t < r1 for t in pulls)


def test_rushk_waits_outside_the_rush(cfg):
    env = fresh_env(cfg)
    env.orders.clear()
    r0, _ = cfg["derived"]["rush_ticks"]
    assert env.t < r0 - H.RushK.lead_ticks
    assert H.RushK(cfg).act(env) == env.WAIT


def test_blind_stocking_wastes_more_shots_than_stocking_around_the_rush(cfg):
    def wasted(name):
        total = 0
        for seed in range(1000, 1010):
            _, events = run_episode(CafeEnv(cfg), make_policy(name, cfg), seed)
            total += sum(e["type"] == "waste" for e in events)
        return total
    assert wasted("alwaysk") > wasted("rushk")
