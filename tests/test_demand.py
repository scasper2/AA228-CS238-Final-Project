"""
Tests for barista.env.demand (spec: docstring of src/barista/env/demand.py).

Statistical tests use fixed seeds, so they are deterministic (never flaky); the tolerances are
several standard errors wide.
"""
from pathlib import Path

import numpy as np
import pytest

from barista.env import demand
from barista.env.demand import Arrival
from barista.env.recipes import DRINKS
from barista.utils.config import load_config
from barista.utils.seeding import make_rng, spawn_rngs

DEFAULT = Path(__file__).parents[1] / "configs" / "default.yaml"
N = 20_000  # samples for frequency checks


@pytest.fixture
def cfg():
    return load_config(DEFAULT)


# ---------------------------------------------------------------- Arrival
def test_arrival_fields():
    a = Arrival(12, "latte", "patient", 70)
    assert (a.tick, a.drink, a.ptype, a.patience) == (12, "latte", "patient", 70)


def test_arrival_is_immutable():
    a = Arrival(12, "latte", "patient", 70)
    with pytest.raises(AttributeError):
        a.tick = 13


# ---------------------------------------------------------------- arrival_prob
@pytest.mark.parametrize("t, rush", [(0, False), (179, False), (180, True), (419, True), (420, False), (719, False)])
def test_arrival_prob_rush_window(cfg, t, rush):
    expected = cfg["derived"]["p_arrival_rush"] if rush else cfg["derived"]["p_arrival_base"]
    assert demand.arrival_prob(t, cfg) == pytest.approx(expected)


# ---------------------------------------------------------------- drink_probs
def test_drink_probs_sum_to_one(cfg):
    assert demand.drink_probs(cfg).sum() == pytest.approx(1.0)


def test_drink_probs_follow_DRINKS_order_not_yaml_order():
    mix = {"latte": 0.7, "espresso": 0.1, "americano": 0.1, "cappuccino": 0.1}  # different key order
    c = load_config(DEFAULT, {"demand.drink_mix": mix})
    p = demand.drink_probs(c)
    for i, d in enumerate(DRINKS):
        assert p[i] == pytest.approx(mix[d])


# ---------------------------------------------------------------- sample_drink
def test_sample_drink_returns_plain_str(cfg):
    d = demand.sample_drink(make_rng(0), cfg)
    assert type(d) is str and d in DRINKS


def test_sample_drink_frequencies(cfg):
    rng = make_rng(1)
    draws = [demand.sample_drink(rng, cfg) for _ in range(N)]
    for d in DRINKS:
        assert draws.count(d) / N == pytest.approx(cfg["demand"]["drink_mix"][d], abs=0.02)


def test_sample_drink_degenerate_mix():
    c = load_config(DEFAULT, {"demand.drink_mix": {"espresso": 0.0, "americano": 0.0, "cappuccino": 0.0, "latte": 1.0}})
    rng = make_rng(2)
    assert all(demand.sample_drink(rng, c) == "latte" for _ in range(100))


# ---------------------------------------------------------------- sample_type
@pytest.mark.parametrize("drink", DRINKS)
def test_sample_type_matches_prior(cfg, drink):
    rng = make_rng(3)
    share = sum(demand.sample_type(rng, drink, cfg) == "impatient" for _ in range(N)) / N
    assert share == pytest.approx(cfg["demand"]["prior_impatient"][drink], abs=0.02)


def test_sample_type_values(cfg):
    rng = make_rng(4)
    assert {demand.sample_type(rng, "latte", cfg) for _ in range(1000)} == {"patient", "impatient"}


# ---------------------------------------------------------------- sample_patience
def test_sample_patience_is_positive_plain_int(cfg):
    rng = make_rng(5)
    for ptype in ["patient", "impatient"]:
        p = demand.sample_patience(rng, ptype, cfg)
        assert type(p) is int and p >= 1


@pytest.mark.parametrize("ptype, mean_ticks", [("patient", 72), ("impatient", 24)])
def test_sample_patience_mean(cfg, ptype, mean_ticks):
    rng = make_rng(6)
    draws = [demand.sample_patience(rng, ptype, cfg) for _ in range(N)]
    assert np.mean(draws) == pytest.approx(mean_ticks, rel=0.05)


# ---------------------------------------------------------------- generate_episode
def test_episode_reproducible(cfg):
    assert demand.generate_episode(make_rng(7), cfg) == demand.generate_episode(make_rng(7), cfg)


def test_episode_differs_between_seeds(cfg):
    assert demand.generate_episode(make_rng(7), cfg) != demand.generate_episode(make_rng(8), cfg)


def test_episode_structure(cfg):
    ep = demand.generate_episode(make_rng(9), cfg)
    ticks = [a.tick for a in ep]
    assert all(isinstance(a, Arrival) for a in ep)
    assert ticks == sorted(ticks)
    assert len(ticks) == len(set(ticks))  # at most one arrival per tick
    assert all(0 <= t < cfg["derived"]["T_END"] for t in ticks)
    assert all(type(a.tick) is int and type(a.drink) is str and type(a.patience) is int for a in ep)


def test_episode_t_start(cfg):
    ep = demand.generate_episode(make_rng(10), cfg, t_start=400)
    assert len(ep) > 0
    assert all(a.tick >= 400 for a in ep)


def test_episode_t_start_at_end_is_empty(cfg):
    assert demand.generate_episode(make_rng(11), cfg, t_start=cfg["derived"]["T_END"]) == []


def test_expected_customers_per_episode(cfg):
    # 15 min * 0.8 + 20 min * 2.0 + 25 min * 0.8 = 72
    counts = [len(demand.generate_episode(make_rng(s), cfg)) for s in range(300)]
    assert np.mean(counts) == pytest.approx(72, abs=2.5)


def test_expected_customers_in_rush(cfg):
    # 20 min * 2.0 = 40 customers between tick 180 and 420
    lo, hi = cfg["derived"]["rush_ticks"]
    counts = [sum(lo <= a.tick < hi for a in demand.generate_episode(make_rng(s), cfg)) for s in range(300)]
    assert np.mean(counts) == pytest.approx(40, abs=2.0)


def test_episode_from_exogenous_stream_is_reproducible(cfg):
    # how the env will call it: the exogenous stream of spawn_rngs(seed, 2)
    a = demand.generate_episode(spawn_rngs(42, 2)[0], cfg)
    b = demand.generate_episode(spawn_rngs(42, 2)[0], cfg)
    assert a == b
