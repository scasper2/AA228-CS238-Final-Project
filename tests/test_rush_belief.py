"""
Tests for barista.env.rush_belief.RushBelief: the Bayes filter over the hidden rush start.
"""
from pathlib import Path

import numpy as np
import pytest

from barista.env.demand import arrival_prob, generate_episode, sample_rush
from barista.env.rush_belief import RushBelief
from barista.utils.config import load_config
from barista.utils.seeding import make_rng

DEFAULT = Path(__file__).parents[1] / "configs" / "default.yaml"


@pytest.fixture(scope="module")
def fixed():
    return load_config(DEFAULT)


@pytest.fixture(scope="module")
def hidden():
    return load_config(DEFAULT, {"demand.rush_start_range_min": [10, 30]})


def filtered_shift(cfg, seed):
    """Run the filter over one whole shift. Returns (true window, belief, P(rush now) for every tick)."""
    rng = make_rng(seed)
    rush = sample_rush(rng, cfg)
    ticks = {a.tick for a in generate_episode(rng, cfg, rush=rush)}
    belief, trace = RushBelief(cfg), []
    for t in range(cfg["derived"]["T_END"]):
        belief.update(t, t in ticks)
        trace.append(belief.p_rush_now(t))
    return rush, belief, trace


# ---------------------------------------------------------------- prior
def test_prior_is_uniform_over_all_possible_starts(hidden):
    b = RushBelief(hidden)
    assert list(b.starts) == list(range(120, 361))
    assert b.w.sum() == pytest.approx(1.0) and np.allclose(b.w, 1 / 241)
    assert b.p_rush_now(0) == 0.0                       # the rush cannot have started yet
    assert b.p_rush_now(240) == pytest.approx(121 / 241)  # half of the possible starts lie at or before minute 20
    assert b.p_rush_now(360) == pytest.approx(240 / 241)  # only the earliest possible rush has ended by minute 30


def test_fixed_rush_is_a_single_certain_hypothesis(fixed):
    b = RushBelief(fixed)
    assert list(b.starts) == [180] and list(b.w) == [1.0]
    for t, arrived in [(0, True), (100, False), (200, True), (500, False)]:
        b.update(t, arrived)
    assert list(b.w) == [1.0]
    assert [b.p_rush_now(t) for t in (179, 180, 419, 420)] == [0.0, 1.0, 1.0, 0.0]
    assert b.sample(make_rng(0)) == (180, 420)


# ---------------------------------------------------------------- update
def test_one_update_is_bayes_rule(hidden):
    b = RushBelief(hidden)
    t = 200
    p = np.where((b.starts <= t) & (t < b.starts + b.length), b.p_rush, b.p_base)
    expected = b.w * p
    expected /= expected.sum()
    b.update(t, True)
    assert np.allclose(b.w, expected)


def test_arrivals_raise_and_silence_lowers_the_rush_probability(hidden):
    busy, quiet = RushBelief(hidden), RushBelief(hidden)
    before = busy.p_rush_now(200)
    for t in range(200, 212):
        busy.update(t, True)
        quiet.update(t, False)
    assert busy.p_rush_now(211) > before > quiet.p_rush_now(211)


def test_weights_stay_a_probability_distribution(hidden):
    _, belief, trace = filtered_shift(hidden, 7)
    assert belief.w.sum() == pytest.approx(1.0) and (belief.w >= 0).all()
    assert all(0.0 <= p <= 1.0 + 1e-9 for p in trace)


def test_no_update_after_closing(hidden):
    b = RushBelief(hidden)
    before = b.w.copy()
    b.update(hidden["derived"]["T_END"], True)
    b.update(hidden["derived"]["T_END"] + 50, False)
    assert np.array_equal(b.w, before)


# ---------------------------------------------------------------- queries
def test_rush_within_grows_with_the_horizon(hidden):
    b = RushBelief(hidden)
    t = 150
    assert b.p_rush_within(t, 0) == pytest.approx(b.p_rush_now(t))
    values = [b.p_rush_within(t, h) for h in (0, 12, 24, 60, 300)]
    assert values == sorted(values) and values[-1] == pytest.approx(1.0)


def test_expected_arrivals_with_a_known_window(fixed):
    b = RushBelief(fixed)
    t, h = 170, 24                                      # 10 ticks before the rush, then 14 ticks inside
    expected = sum(arrival_prob(u, fixed) for u in range(t + 1, t + h + 1))
    assert b.expected_arrivals(t, h) == pytest.approx(expected)
    assert b.expected_arrivals(fixed["derived"]["T_END"] - 3, 24) == pytest.approx(2 * fixed["derived"]["p_arrival_base"])


def test_expected_arrivals_lie_between_calm_and_rush(hidden):
    b = RushBelief(hidden)
    value = b.expected_arrivals(150, 24)
    assert 24 * hidden["derived"]["p_arrival_base"] < value < 24 * hidden["derived"]["p_arrival_rush"]


# ---------------------------------------------------------------- sample
def test_sample_is_a_valid_window_and_reproducible(hidden):
    b = RushBelief(hidden)
    r0, r1 = b.sample(make_rng(1))
    assert isinstance(r0, int) and 120 <= r0 <= 360 and r1 - r0 == 240
    assert b.sample(make_rng(1)) == (r0, r1)


def test_samples_follow_the_belief(hidden):
    rush, belief, _ = filtered_shift(hidden, 3)
    rng = make_rng(0)
    starts = np.array([belief.sample(rng)[0] for _ in range(2000)])
    assert starts.mean() == pytest.approx(float((belief.starts * belief.w).sum()), abs=3)


# ---------------------------------------------------------------- does it find the rush?
def test_filter_locates_the_rush_in_most_shifts(hidden):
    start_error, during, before = [], [], []
    for seed in range(100):
        rush, belief, trace = filtered_shift(hidden, seed)
        start_error.append(abs(int(belief.starts[belief.w.argmax()]) - rush[0]))
        during.append(trace[rush[0] + 60])              # five minutes into the rush
        before.append(trace[rush[0] - 36])              # three minutes before it
    assert np.mean(np.array(start_error) <= 24) >= 0.75     # start found within two minutes (measured: 0.87)
    assert np.mean(np.array(during) > 0.9) >= 0.70          # confident during the rush (measured: 0.84)
    assert np.mean(np.array(before) < 0.5) >= 0.75          # not yet convinced before it (measured: 0.87)
