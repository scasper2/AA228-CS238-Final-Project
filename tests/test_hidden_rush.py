"""
Tests for the hidden-rush scenario, step 1: config key and demand model.

Without `demand.rush_start_range_min` nothing may change: same customers for every seed, so all
earlier results stay valid. With the key, every shift gets its own rush window from its seed.
"""
from pathlib import Path

import numpy as np
import pytest

from barista.env.cafe_env import CafeEnv
from barista.env.demand import arrival_prob, generate_episode, sample_rush
from barista.evaluation.metrics import episode_metrics
from barista.evaluation.runner import run_episode
from barista.policies.base import make_policy
from barista.utils.config import load_config
from barista.utils.seeding import make_rng

DEFAULT = Path(__file__).parents[1] / "configs" / "default.yaml"
HIDDEN = {"demand.rush_start_range_min": [10, 30]}


@pytest.fixture(scope="module")
def fixed():
    return load_config(DEFAULT)


@pytest.fixture(scope="module")
def hidden():
    return load_config(DEFAULT, HIDDEN)


# ---------------------------------------------------------------- config
def test_default_config_has_a_fixed_rush(fixed):
    assert fixed["demand"]["rush_start_range_min"] is None
    assert fixed["derived"]["rush_start_ticks"] is None
    assert fixed["derived"]["rush_length_ticks"] == 240
    assert tuple(fixed["derived"]["rush_ticks"]) == (180, 420)


def test_hidden_config_derives_the_start_range_in_ticks(hidden):
    assert tuple(hidden["derived"]["rush_start_ticks"]) == (120, 360)
    assert hidden["derived"]["rush_length_ticks"] == 240


@pytest.mark.parametrize("bad", [[30, 10], [-1, 20], [10, 45]])     # reversed, negative, rush would end after closing
def test_start_range_is_validated(bad):
    with pytest.raises(ValueError):
        load_config(DEFAULT, {"demand.rush_start_range_min": bad})


# ---------------------------------------------------------------- sample_rush
def test_fixed_rush_is_returned_without_using_the_random_stream(fixed):
    rng, untouched = make_rng(5), make_rng(5)
    assert tuple(sample_rush(rng, fixed)) == (180, 420)
    assert rng.random() == untouched.random()          # no random number was consumed


def test_hidden_rush_lies_in_the_range_and_keeps_its_length(hidden):
    lo, hi = hidden["derived"]["rush_start_ticks"]
    for seed in range(200):
        r0, r1 = sample_rush(make_rng(seed), hidden)
        assert isinstance(r0, int) and lo <= r0 <= hi
        assert r1 - r0 == hidden["derived"]["rush_length_ticks"]
        assert r1 <= hidden["derived"]["T_END"]


def test_hidden_rush_depends_on_the_seed_only(hidden):
    assert sample_rush(make_rng(3), hidden) == sample_rush(make_rng(3), hidden)
    starts = {sample_rush(make_rng(seed), hidden)[0] for seed in range(50)}
    assert len(starts) > 20                             # really different from shift to shift


def test_hidden_rush_start_is_roughly_uniform(hidden):
    starts = np.array([sample_rush(make_rng(seed), hidden)[0] for seed in range(2000)])
    assert starts.mean() == pytest.approx(240, abs=8)
    assert starts.min() <= 125 and starts.max() >= 355


# ---------------------------------------------------------------- arrival_prob / generate_episode
def test_arrival_prob_follows_the_given_window(fixed):
    base, rush = fixed["derived"]["p_arrival_base"], fixed["derived"]["p_arrival_rush"]
    window = (300, 540)
    assert arrival_prob(299, fixed, window) == base
    assert arrival_prob(300, fixed, window) == rush
    assert arrival_prob(539, fixed, window) == rush
    assert arrival_prob(540, fixed, window) == base
    assert arrival_prob(200, fixed) == rush             # without a window: the fixed one from the config


def test_generate_episode_without_window_is_unchanged(fixed):
    assert generate_episode(make_rng(11), fixed) == generate_episode(make_rng(11), fixed, rush=(180, 420))


def test_customers_cluster_in_the_given_window(fixed):
    window = (360, 600)
    inside = outside = 0
    for seed in range(100):
        for a in generate_episode(make_rng(seed), fixed, rush=window):
            if window[0] <= a.tick < window[1]:
                inside += 1
            else:
                outside += 1
    assert inside / 100 == pytest.approx(40, abs=2.5)   # 20 min * 2.0 per min
    assert outside / 100 == pytest.approx(32, abs=2.5)  # 40 min * 0.8 per min


# ---------------------------------------------------------------- regression anchor
def test_fixed_scenario_still_gives_the_known_fifo_score(fixed):
    # FIFO on evaluation seed 1000 scored 1412.35 before the hidden rush existed; the customers must not change.
    env = CafeEnv(fixed)
    G, events = run_episode(env, make_policy("fifo", fixed), 1000)
    assert episode_metrics(events, G, fixed)["score"] == pytest.approx(1412.35, abs=0.01)
