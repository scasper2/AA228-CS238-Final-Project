"""
Tests for barista.env.observation (the DQN input).

Layout of the vector with the default config (67 numbers):
    slots       6 x 9   occupied, drink one-hot (4), in_dispenser, progress, time_to_ready, wait
    dispensers  4 x 2   occupied, remaining            (order of recipes.DISPENSER)
    shelf       2       remaining life of each buffered shot
    global      3       shot brewing, time, demand
"""
from pathlib import Path

import numpy as np
import pytest

from barista.env import observation as O
from barista.env.cafe_env import CafeEnv
from barista.env.recipes import DISPENSER, DRINKS
from barista.policies.base import make_policy
from barista.utils.config import load_config

DEFAULT = Path(__file__).parents[1] / "configs" / "default.yaml"
SLOT = 5 + len(DRINKS)


@pytest.fixture(scope="module")
def cfg():
    return load_config(DEFAULT)


def fresh_env(cfg, seed=1000):
    env = CafeEnv(cfg)
    env.reset(seed)
    return env


def env_with_first_customer(cfg, seed=1000):
    env = fresh_env(cfg, seed)
    while not env.orders:
        env.step(env.WAIT)
    return env


def blocks(env, vec):
    """Split the vector into (slots [N_MAX x SLOT], dispensers [4 x 2], shelf [B_MAX], global [3])."""
    n = env.N_MAX * SLOT
    d = n + 2 * len(DISPENSER)
    return vec[:n].reshape(env.N_MAX, SLOT), vec[n:d].reshape(len(DISPENSER), 2), vec[d:d + env.B_MAX], vec[d + env.B_MAX:]


# ---------------------------------------------------------------- shape and range
def test_obs_dim_default(cfg):
    assert O.obs_dim(cfg) == 6 * 9 + 4 * 2 + 2 + 3 == 67


def test_obs_dim_follows_the_config():
    small = load_config(DEFAULT, {"cafe.n_max_orders": 4, "cafe.shot_buffer_max": 1})
    assert O.obs_dim(small) == 4 * 9 + 4 * 2 + 1 + 3
    assert O.encode(fresh_env(small)).shape == (O.obs_dim(small),)


@pytest.mark.parametrize("name", ["random", "rushk"])
def test_shape_dtype_and_range_over_whole_episodes(cfg, name):
    env = fresh_env(cfg, 1001)
    policy = make_policy(name, cfg)
    while not env.done():
        vec = O.encode(env)
        assert vec.shape == (O.obs_dim(cfg),) and vec.dtype == np.float32
        assert np.all(np.isfinite(vec)) and vec.min() >= 0.0 and vec.max() <= 1.5
        env.step(policy.act(env))


def test_encode_does_not_change_the_env(cfg):
    env = env_with_first_customer(cfg)
    before = (env.t, env.valid_actions(), repr(env.orders), repr(env.dispensers), list(env.buffer.created))
    O.encode(env)
    assert before == (env.t, env.valid_actions(), repr(env.orders), repr(env.dispensers), list(env.buffer.created))


# ---------------------------------------------------------------- slots
def test_empty_cafe_has_all_zero_slots_and_dispensers(cfg):
    env = fresh_env(cfg)
    env.orders.clear()
    slots, disp, shelf, glob = blocks(env, O.encode(env))
    assert not slots.any() and not disp.any() and not shelf.any()
    assert glob[0] == 0.0 and glob[1] == 0.0          # no shot brewing, shift just started


def test_waiting_order(cfg):
    env = env_with_first_customer(cfg)
    order = env.orders[0]
    slots, disp, _, _ = blocks(env, O.encode(env))
    assert slots[0, 0] == 1.0                                       # occupied
    assert list(slots[0, 1:5]) == [float(d == order.drink) for d in DRINKS]
    assert slots[0, 5] == 0.0 and slots[0, 6] == 0.0 and slots[0, 7] == 0.0
    assert slots[0, 8] == pytest.approx(order.wait(env.t) / (6 * cfg["derived"]["ticks_per_min"]))
    assert not slots[1:].any() and not disp.any()


def test_cup_in_the_coffee_machine(cfg):
    env = env_with_first_customer(cfg)
    env.orders[0].drink = "latte"
    env._apply(0)                                                   # place the cup, no tick passes
    slots, disp, _, _ = blocks(env, O.encode(env))
    scale = max(env.dispense) + 2 * env.MOVE
    left = env.MOVE + env.dispense[DISPENSER["COFFEE"]]
    assert list(slots[0, 1:5]) == [0.0, 0.0, 0.0, 1.0]              # latte is the fourth drink
    assert slots[0, 5] == 1.0                                       # in a dispenser
    assert slots[0, 6] == 0.0                                       # first of two steps
    assert slots[0, 7] == pytest.approx(left / scale)
    coffee = DISPENSER["COFFEE"]
    assert disp[coffee, 0] == 1.0                                   # machine occupied
    assert disp[coffee, 1] == pytest.approx(left / scale)
    assert not np.delete(disp, coffee, axis=0).any()


def test_finished_cup_still_occupies_its_dispenser(cfg):
    env = env_with_first_customer(cfg)
    env._apply(0)
    env.t = env.orders[0].ready_at + 3                              # long done, nobody moved the cup
    slots, disp, _, _ = blocks(env, O.encode(env))
    assert slots[0, 5] == 1.0 and slots[0, 7] == 0.0                # in dispenser, nothing left to wait for
    assert disp[DISPENSER["COFFEE"], 0] == 1.0                      # the cup blocks the machine
    assert disp[DISPENSER["COFFEE"], 1] == 0.0


def test_progress_after_the_first_step(cfg):
    env = env_with_first_customer(cfg)
    env.orders[0].drink = "latte"
    env._apply(0)
    env.t = env.orders[0].ready_at
    env.arm_free_at = env.t
    env._apply(0)                                                   # coffee -> milk
    slots, disp, _, _ = blocks(env, O.encode(env))
    assert slots[0, 6] == pytest.approx(0.5)
    assert disp[DISPENSER["MILK"], 0] == 1.0 and disp[DISPENSER["COFFEE"], 0] == 0.0


def test_wait_is_capped(cfg):
    env = env_with_first_customer(cfg)
    env.t += 10_000
    slots, _, _, _ = blocks(env, O.encode(env))
    assert slots[0, 8] == pytest.approx(1.5)


# ---------------------------------------------------------------- shots
def test_brewing_shot_and_shelf_life(cfg):
    env = fresh_env(cfg)
    env.orders.clear()
    env._apply(env.PRE_SHOT)
    _, disp, shelf, glob = blocks(env, O.encode(env))
    assert glob[0] == 1.0 and disp[DISPENSER["COFFEE"], 0] == 1.0 and not shelf.any()

    env.dispensers[DISPENSER["COFFEE"]].occupant = None             # shot arrives on the shelf
    env.buffer.add(env.t)
    _, _, shelf, glob = blocks(env, O.encode(env))
    assert glob[0] == 0.0 and shelf[0] == pytest.approx(1.0) and shelf[1] == 0.0

    env.t += env.TAU // 2
    _, _, shelf, _ = blocks(env, O.encode(env))
    assert shelf[0] == pytest.approx(1 - (env.TAU // 2) / env.TAU)


# ---------------------------------------------------------------- global features
def test_time_and_demand_features(cfg):
    env = fresh_env(cfg)
    env.orders.clear()
    r0, r1 = cfg["derived"]["rush_ticks"]
    base = cfg["derived"]["p_arrival_base"] / cfg["derived"]["p_arrival_rush"]
    for t, demand in [(0, base), (r0, 1.0), (r1 - 1, 1.0), (r1, base), (env.T_END, 0.0)]:
        env.t = t
        glob = blocks(env, O.encode(env))[3]
        assert glob[1] == pytest.approx(min(t / env.T_END, 1.5))
        assert glob[2] == pytest.approx(demand)


# ---------------------------------------------------------------- what the network must not see
def test_observation_does_not_depend_on_future_arrivals(cfg):
    env = env_with_first_customer(cfg)
    other = env.clone()
    other.reseed(4242)                                              # same present, different future
    assert env.arrivals != other.arrivals
    assert np.array_equal(O.encode(env), O.encode(other))


def test_mask_matches_the_env(cfg):
    env = env_with_first_customer(cfg)
    assert np.array_equal(O.mask(env), env.valid_mask())
    assert O.mask(env).dtype == bool and O.mask(env).shape == (env.n_actions,)
