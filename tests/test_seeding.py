"""
Tests for barista.utils.seeding (spec: docstring of src/barista/utils/seeding.py).
"""
import random
from pathlib import Path

import numpy as np
import pytest

from barista.utils import seeding
from barista.utils.config import load_config

DEFAULT = Path(__file__).parents[1] / "configs" / "default.yaml"


# ---------------------------------------------------------------- make_rng
def test_make_rng_returns_generator():
    assert isinstance(seeding.make_rng(0), np.random.Generator)


def test_same_seed_same_draws():
    a = seeding.make_rng(42).random(5)
    b = seeding.make_rng(42).random(5)
    assert np.array_equal(a, b)


def test_different_seeds_different_draws():
    a = seeding.make_rng(1).random(5)
    b = seeding.make_rng(2).random(5)
    assert not np.array_equal(a, b)


# ---------------------------------------------------------------- spawn_rngs
def test_spawn_returns_n_generators():
    rngs = seeding.spawn_rngs(0, 2)
    assert len(rngs) == 2
    assert all(isinstance(r, np.random.Generator) for r in rngs)


def test_spawn_reproducible():
    a = [r.random(5) for r in seeding.spawn_rngs(7, 2)]
    b = [r.random(5) for r in seeding.spawn_rngs(7, 2)]
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_spawned_streams_differ():
    exo, noise = seeding.spawn_rngs(7, 2)
    assert not np.array_equal(exo.random(5), noise.random(5))


def test_crn_noise_usage_does_not_change_exogenous_stream():
    # policy A uses no action noise, policy B uses a lot -> customers must be identical
    exo_a, _ = seeding.spawn_rngs(123, 2)
    arrivals_a = exo_a.random(10)

    exo_b, noise_b = seeding.spawn_rngs(123, 2)
    noise_b.random(1000)
    arrivals_b = exo_b.random(10)

    assert np.array_equal(arrivals_a, arrivals_b)


# ---------------------------------------------------------------- seed lists
def test_eval_seeds_default():
    assert seeding.eval_seeds(load_config(DEFAULT)) == list(range(1000, 1100))


def test_train_and_eval_seeds_disjoint():
    ev = set(seeding.eval_seeds(load_config(DEFAULT)))
    train = {seeding.train_seed(i) for i in range(100_000)}
    assert ev.isdisjoint(train)


def test_new_seed_is_valid_int_and_reproducible():
    s1 = seeding.new_seed(seeding.make_rng(5))
    s2 = seeding.new_seed(seeding.make_rng(5))
    assert isinstance(s1, int) and 0 <= s1 < 2**32
    assert s1 == s2
    seeding.make_rng(s1)  # must be usable as a seed


# ---------------------------------------------------------------- seed_everything
def test_seed_everything_python_and_numpy():
    seeding.seed_everything(0)
    a = (random.random(), np.random.rand())
    seeding.seed_everything(0)
    b = (random.random(), np.random.rand())
    assert a == b


def test_seed_everything_torch():
    torch = pytest.importorskip("torch")
    seeding.seed_everything(0)
    a = torch.rand(3)
    seeding.seed_everything(0)
    b = torch.rand(3)
    assert torch.equal(a, b)
