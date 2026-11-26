"""
Tests for several coffee machines (`cafe.n_coffee_machines`).

Every machine is a unit with its own name: "COFFEE", "COFFEE2", ... A recipe step names the kind
("COFFEE"); the env picks a free unit of that kind and stores the unit name in `order.location`.
With one machine nothing may change (the regression anchor in test_hidden_rush.py guards that).
"""
from pathlib import Path

import numpy as np
import pytest

from barista.env import observation as O
from barista.env.cafe_env import CafeEnv
from barista.env.entities import Order
from barista.evaluation.runner import run_episode
from barista.policies import heuristics as H
from barista.policies.base import make_policy
from barista.utils.config import load_config

DEFAULT = Path(__file__).parents[1] / "configs" / "default.yaml"
TWO = {"cafe.n_coffee_machines": 2}
SHORT = {"time.episode_minutes": 20, "demand.rush_window_min": [8, 14]}
SATURATED = {"demand.base_rate_per_min": 6.0, "demand.rush_rate_per_min": 6.0,
             "time.episode_minutes": 30, "demand.rush_window_min": [5, 10]}


@pytest.fixture(scope="module")
def one():
    return load_config(DEFAULT)


@pytest.fixture(scope="module")
def two():
    return load_config(DEFAULT, TWO)


def empty_cafe(cfg):
    """A café at t=0 without customers, now or later. Orders are added by hand with `add`."""
    env = CafeEnv(cfg)
    env.reset(1000)
    env.arrivals, env.orders, env.next_id = {}, [], 0
    return env


def add(env, drink):
    order = Order(order_id=env.next_id, drink=drink, arrival=env.t, belief=0.0, _ptype=None, _patience=None)
    env.orders.append(order)
    env.next_id += 1
    return order


def unit(env, name):
    return env.dispensers[env.unit_idx[name]]


def act(env, action):
    """Apply one action without letting time pass (like the game does), so states can be built tick by tick."""
    assert action in env.valid_actions(), f"action {action} is not valid at t={env.t}"
    env._apply(action)


def tick(env, n=1):
    for _ in range(n):
        env._tick()


def wait_until(env, when):
    while env.t < when:
        env._tick()


# ---------------------------------------------------------------- config
def test_default_is_one_machine_and_one_arm(one):
    assert one["cafe"]["n_coffee_machines"] == 1 and one["cafe"]["n_arms"] == 1


@pytest.mark.parametrize("key", ["cafe.n_coffee_machines", "cafe.n_arms"])
@pytest.mark.parametrize("bad", [0, -1, 1.5, True])
def test_counts_must_be_positive_integers(key, bad):
    with pytest.raises(ValueError):
        load_config(DEFAULT, {key: bad})


# ---------------------------------------------------------------- units
def test_one_machine_has_the_four_old_units(one):
    env = empty_cafe(one)
    assert env.units == ["COFFEE", "WATER", "MILK", "FOAM"]
    assert len(env.dispensers) == 4


def test_extra_machines_are_appended_so_old_positions_stay(two):
    env = empty_cafe(two)
    assert env.units == ["COFFEE", "WATER", "MILK", "FOAM", "COFFEE2"]
    assert [env.unit_idx[n] for n in env.units] == [0, 1, 2, 3, 4]
    assert env.unit_kind["COFFEE2"] == "COFFEE" and env.unit_kind["MILK"] == "MILK"
    assert len(env.dispensers) == 5
    three = empty_cafe(load_config(DEFAULT, {"cafe.n_coffee_machines": 3}))
    assert three.units[4:] == ["COFFEE2", "COFFEE3"] and len(three.dispensers) == 6


# ---------------------------------------------------------------- cups
def test_with_one_machine_the_second_cup_has_to_wait(one):
    env = empty_cafe(one)
    first, _ = add(env, "latte"), add(env, "latte")
    act(env, 0)
    tick(env)                                                    # arm is free again
    assert first.location == "COFFEE"
    assert 1 not in env.valid_actions()


def test_with_two_machines_two_cups_brew_at_the_same_time(two):
    env = empty_cafe(two)
    first, second, _ = add(env, "latte"), add(env, "espresso"), add(env, "latte")
    act(env, 0)
    tick(env)
    assert first.location == "COFFEE"
    act(env, 1)
    assert second.location == "COFFEE2"
    assert unit(env, "COFFEE").occupant == first.order_id and unit(env, "COFFEE2").occupant == second.order_id
    assert second.ready_at - first.ready_at == env.MOVE          # same brewing time, started one arm move later
    tick(env)
    assert 2 not in env.valid_actions()                          # both machines taken: the third cup waits


def test_a_cup_frees_its_own_machine_when_it_moves_on(two):
    env = empty_cafe(two)
    first, second = add(env, "latte"), add(env, "latte")
    act(env, 0)
    tick(env)
    act(env, 1)
    wait_until(env, second.ready_at)
    act(env, 1)                                                  # second cup: COFFEE2 -> MILK
    assert second.location == "MILK"
    assert unit(env, "COFFEE2").free() and unit(env, "COFFEE").occupant == first.order_id


def test_an_espresso_is_delivered_from_the_second_machine(two):
    env = empty_cafe(two)
    add(env, "latte")
    espresso = add(env, "espresso")
    act(env, 0)
    tick(env)
    act(env, 1)
    assert espresso.location == "COFFEE2"
    wait_until(env, espresso.ready_at)
    act(env, env.orders.index(espresso))
    assert unit(env, "COFFEE2").free()
    tick(env, env.DELIVER)
    assert espresso not in env.orders
    assert any(e["type"] == "deliver" and e["order_id"] == espresso.order_id for e in env.events)


def test_the_first_free_machine_is_used(two):
    env = empty_cafe(two)
    first, second = add(env, "espresso"), add(env, "espresso")
    act(env, 0)
    tick(env)
    act(env, 1)
    wait_until(env, first.ready_at)
    act(env, 0)                                                  # deliver the first espresso: COFFEE is free again
    tick(env, env.DELIVER)
    third = add(env, "espresso")
    act(env, env.orders.index(third))
    assert third.location == "COFFEE" and second.location == "COFFEE2"


# ---------------------------------------------------------------- shots
def shot_time(env):
    return env.MOVE + env.dispense[0] + env.MOVE                 # walk there, brew, carry to the shelf


def test_a_shot_is_pulled_on_the_free_machine(two):
    env = empty_cafe(two)
    add(env, "latte")
    act(env, 0)
    tick(env)
    start = env.t
    act(env, env.PRE_SHOT)
    assert unit(env, "COFFEE2").occupant == "SHOT"
    wait_until(env, start + shot_time(env) - 1)
    assert len(env.buffer) == 0 and unit(env, "COFFEE2").occupant == "SHOT"
    tick(env)
    assert len(env.buffer) == 1 and unit(env, "COFFEE2").free()


def test_two_shots_can_brew_at_the_same_time(two):
    env = empty_cafe(two)
    act(env, env.PRE_SHOT)
    tick(env)
    act(env, env.PRE_SHOT)
    assert unit(env, "COFFEE").occupant == "SHOT" and unit(env, "COFFEE2").occupant == "SHOT"
    assert H.shots_in_pipeline(env) == 2
    tick(env)
    assert env.PRE_SHOT not in env.valid_actions()
    wait_until(env, 1 + shot_time(env))
    assert len(env.buffer) == 2 and H.shots_in_pipeline(env) == 2
    assert all(d.free() for d in env.dispensers)


def test_brewing_shots_count_towards_the_shelf_limit(two):
    # One shot on the shelf, one brewing: the shelf (B_MAX = 2) is spoken for, no third shot.
    env = empty_cafe(two)
    act(env, env.PRE_SHOT)
    wait_until(env, shot_time(env))
    assert len(env.buffer) == 1
    act(env, env.PRE_SHOT)
    tick(env)                                                    # arm free, second machine free
    assert env._free_unit("COFFEE") is not None
    assert env.PRE_SHOT not in env.valid_actions()


@pytest.mark.parametrize("seed", [1000, 1001, 1002])
def test_the_shelf_never_overflows(seed):
    cfg = load_config(DEFAULT, {**TWO, **SHORT})
    env = CafeEnv(cfg)
    env.reset(seed)
    policy = make_policy("random", cfg)
    policy.reset()
    while not env.done():
        env.step(policy.act(env))
        assert len(env.buffer) <= env.B_MAX


def test_a_buffered_shot_skips_the_machines(two):
    env = empty_cafe(two)
    act(env, env.PRE_SHOT)
    wait_until(env, shot_time(env))
    latte = add(env, "latte")
    act(env, 0)
    assert latte.location == "MILK" and len(env.buffer) == 0
    assert unit(env, "COFFEE").free() and unit(env, "COFFEE2").free()


# ---------------------------------------------------------------- observation
def test_observation_grows_by_two_numbers_per_extra_machine(one, two):
    assert O.obs_dim(one) == 67
    assert O.obs_dim(two) == 69
    assert O.obs_dim(load_config(DEFAULT, {"cafe.n_coffee_machines": 3})) == 71
    assert O.encode(empty_cafe(two)).shape == (69,)


def test_observation_shows_the_second_machine(two):
    env = empty_cafe(two)
    add(env, "latte"), add(env, "latte")
    act(env, 0)
    tick(env)
    act(env, 1)
    vec = O.encode(env)
    start = env.N_MAX * O.SLOT_FEATURES
    disp = vec[start:start + 2 * len(env.units)].reshape(len(env.units), 2)
    assert disp[env.unit_idx["COFFEE"], 0] == 1.0 and disp[env.unit_idx["COFFEE2"], 0] == 1.0
    assert disp[env.unit_idx["COFFEE2"], 1] > disp[env.unit_idx["COFFEE"], 1] > 0.0
    assert disp[env.unit_idx["MILK"], 0] == 0.0


def test_shot_flag_sees_a_shot_on_the_second_machine(two):
    env = empty_cafe(two)
    add(env, "latte")
    act(env, 0)
    tick(env)
    assert O.encode(env)[-3] == 0.0
    act(env, env.PRE_SHOT)
    assert unit(env, "COFFEE2").occupant == "SHOT" and O.encode(env)[-3] == 1.0


@pytest.mark.parametrize("name", ["random", "rushk"])
def test_observation_stays_in_range_over_whole_episodes(name):
    cfg = load_config(DEFAULT, {**TWO, **SHORT})
    env = CafeEnv(cfg)
    env.reset(1001)
    policy = make_policy(name, cfg)
    policy.reset()
    while not env.done():
        vec = O.encode(env)
        assert vec.shape == (O.obs_dim(cfg),) and np.all(np.isfinite(vec))
        assert vec.min() >= 0.0 and vec.max() <= 1.5
        env.step(policy.act(env))


# ---------------------------------------------------------------- policies and whole shifts
@pytest.mark.parametrize("name", ["random", "fifo", "gcmu", "shotqueue", "alwaysk", "rushk", "beliefk"])
def test_every_rule_plays_a_whole_shift_with_two_machines(name):
    cfg = load_config(DEFAULT, {**TWO, **SHORT})
    env = CafeEnv(cfg)
    env.reset(1000)
    policy = make_policy(name, cfg)
    policy.reset()
    while not env.done():
        action = policy.act(env)
        assert action in env.valid_actions(), f"{name} chose invalid action {action} at t={env.t}"
        env.step(action)
        occupants = [d.occupant for d in env.dispensers if d.occupant not in (None, "SHOT")]
        assert len(occupants) == len(set(occupants))             # no cup stands in two units
        for o in env.orders:
            if o.in_dispenser():
                assert unit(env, o.location).occupant == o.order_id
    assert not env.orders and env.t < env.T_LIMIT


def test_two_machine_shifts_are_reproducible(two):
    first = run_episode(CafeEnv(two), make_policy("rushk", two), 1002)
    second = run_episode(CafeEnv(two), make_policy("rushk", two), 1002)
    assert first == second


def test_customers_do_not_depend_on_the_number_of_machines(one, two):
    a, b = CafeEnv(one), CafeEnv(two)
    a.reset(1003), b.reset(1003)
    assert a.arrivals == b.arrivals                              # common random numbers across variants


def test_clone_has_its_own_machines(two):
    env = empty_cafe(two)
    add(env, "latte")
    sim = env.clone()
    sim.step(0)
    sim.step(sim.PRE_SHOT)
    assert all(d.free() for d in env.dispensers)


# ---------------------------------------------------------------- capacity
def delivered_during_shift(cfg, name, seed):
    env = CafeEnv(cfg)
    _, events = run_episode(env, make_policy(name, cfg), seed)
    return sum(e["type"] == "deliver" and e["t"] <= env.T_END for e in events)


def test_a_second_machine_raises_the_capacity():
    single = load_config(DEFAULT, SATURATED)
    double = load_config(DEFAULT, {**SATURATED, **TWO})
    for seed in (1000, 1001, 1002):
        assert delivered_during_shift(double, "fifo", seed) >= 1.5 * delivered_during_shift(single, "fifo", seed)
