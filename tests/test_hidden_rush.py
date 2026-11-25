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


# ---------------------------------------------------------------- step 3: wiring in CafeEnv
def run_shift(cfg, seed, name="fifo"):
    env = CafeEnv(cfg)
    env.reset(seed)
    policy = make_policy(name, cfg)
    policy.reset()
    while not env.done():
        env.step(policy.act(env))
    return env


def test_env_draws_its_rush_window_from_the_seed(hidden, fixed):
    for seed in (1000, 1001, 1002):
        env = CafeEnv(hidden)
        env.reset(seed)
        rng = make_rng(seed)
        window = sample_rush(rng, hidden)
        assert tuple(env._rush) == tuple(window)
        assert list(env.arrivals.values()) == generate_episode(rng, hidden, rush=window)
    starts = set()
    for seed in range(1000, 1020):
        env = CafeEnv(hidden)
        env.reset(seed)
        starts.add(env._rush[0])
    assert len(starts) > 10
    env = CafeEnv(fixed)
    env.reset(1000)
    assert tuple(env._rush) == (180, 420)


def test_env_keeps_a_belief_and_updates_it_every_tick(hidden):
    hits = 0
    for seed in range(1000, 1020):
        env = run_shift(hidden, seed)
        assert env.belief.w.sum() == pytest.approx(1.0)
        estimate = int(env.belief.starts[env.belief.w.argmax()])
        hits += abs(estimate - env._rush[0]) <= 24
    assert hits >= 14                                   # the env's own filter finds the true start in most shifts


def test_belief_is_uninformed_at_the_start_and_sharp_at_the_end(hidden):
    env = CafeEnv(hidden)
    env.reset(1000)
    assert env.belief.w.max() < 0.02                    # 241 hypotheses, one observation
    env = run_shift(hidden, 1000)
    assert env.belief.w.max() > 0.02


def test_reseed_takes_its_window_from_the_belief_not_from_the_truth(hidden):
    env = CafeEnv(hidden)
    env.reset(1000)
    truth = tuple(env._rush)
    drawn = set()
    for seed in range(60):
        sim = env.clone()
        sim.reseed(seed)
        drawn.add(tuple(sim._rush))
        lo, hi = hidden["derived"]["rush_start_ticks"]
        assert lo <= sim._rush[0] <= hi
    assert len(drawn) > 30                              # many different hypotheses, not always the true window
    assert tuple(env._rush) == truth                    # planning on a clone leaves the real env alone


def test_reseed_with_an_explicit_window_uses_it(hidden):
    env = CafeEnv(hidden)
    env.reset(1000)
    sim = env.clone()
    sim.reseed(5, rush=(300, 540))
    assert tuple(sim._rush) == (300, 540)
    assert all(tick > env.t for tick in sim.arrivals)
    rng = make_rng(5)
    assert list(sim.arrivals.values()) == generate_episode(rng, hidden, t_start=env.t + 1, rush=(300, 540))


def test_reseed_in_the_fixed_scenario_is_unchanged(fixed):
    env = CafeEnv(fixed)
    env.reset(1000)
    sim = env.clone()
    sim.reseed(77)
    assert list(sim.arrivals.values()) == generate_episode(make_rng(77), fixed, t_start=env.t + 1)
    assert tuple(sim._rush) == (180, 420)


def test_clone_has_its_own_belief(hidden):
    env = CafeEnv(hidden)
    env.reset(1000)
    sim = env.clone()
    before = env.belief.w.copy()
    for _ in range(50):
        sim.step(sim.WAIT)
    assert np.array_equal(env.belief.w, before)
    assert not np.array_equal(sim.belief.w, before)


# ---------------------------------------------------------------- step 4: BeliefK
def test_beliefk_is_registered(hidden):
    assert make_policy("beliefk", hidden).name == "beliefk"


def test_beliefk_equals_rushk_when_the_window_is_known(fixed):
    from barista.policies.heuristics import BeliefK, RushK
    same_lead = type("SameLead", (BeliefK,), {"k": RushK.k, "lead_ticks": RushK.lead_ticks})
    for seed in (1000, 1001, 1002):
        belief = run_episode(CafeEnv(fixed), same_lead(fixed), seed)
        clock = run_episode(CafeEnv(fixed), RushK(fixed), seed)
        assert belief == clock


def test_beliefk_only_pulls_shots_when_the_belief_is_above_its_threshold(hidden):
    env = CafeEnv(hidden)
    env.reset(1003)
    policy = make_policy("beliefk", hidden)
    pulls = 0
    while not env.done():
        action = policy.act(env)
        assert action in env.valid_actions()
        if action == env.PRE_SHOT:
            pulls += 1
            assert env.belief.p_rush_within(env.t, policy.lead_ticks) > policy.threshold
        env.step(action)
    assert pulls > 0


def test_beliefk_does_not_read_the_true_window(hidden):
    # same observations, different hidden truth: the decision must be the same
    env = CafeEnv(hidden)
    env.reset(1004)
    policy = make_policy("beliefk", hidden)
    for _ in range(40):
        env.step(policy.act(env))
    other = env.clone()
    other._rush = (other._rush[0] + 100, other._rush[1] + 100)
    assert policy.act(env) == policy.act(other)
