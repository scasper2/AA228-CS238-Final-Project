"""
Stochastic demand model: who arrives when and what they order.

Everything here is exogenous: it never depends on the policy's actions. The env calls
generate_episode once in reset() and again in reseed() for the ticks after the current one
(rollout, MCTS). All numbers come from the config, never hard-coded.

Arrival (NamedTuple)
    tick      int   arrival tick
    drink     str   one of recipes.DRINKS
    ptype     str   legacy field of the old patience model; sampled but not used by the env
    patience  int   legacy field, not used by the env

arrival_prob(t, config, rush=None) -> float
    p_arrival_rush inside the rush window, else p_arrival_base; rush defaults to derived["rush_ticks"]
drink_probs(config) -> np.ndarray
    drink mix in the order of DRINKS (never YAML key order)
sample_drink(rng, config) -> str
sample_type, sample_patience
    legacy; still called in generate_episode so that the random stream, and with it every
    seed's customers, stays the same as in the reported results
generate_episode(rng, config, t_start=0, rush=None) -> list[Arrival]
    one Bernoulli draw per tick in [t_start, T_END): at most one arrival per tick, sorted by tick
sample_rush(rng, config) -> (start, end) in ticks
    the fixed window, or with demand.rush_start_range_min a start drawn uniformly from that range

Conventions:
    - order ids are assigned by the env when a customer enters the queue
    - customers never abandon; an arrival that finds the queue full is turned away by the env

Expected customers per shift: default.yaml 15 * 0.8 + 20 * 2.0 + 25 * 0.8 = 72,
two_machines.yaml 15 * 1.6 + 20 * 3.5 + 25 * 1.6 = 134.
"""

from typing import NamedTuple
from barista.env.recipes import DRINKS
import numpy as np


class Arrival(NamedTuple):
    tick: int
    drink: str
    ptype: str
    patience: int


def arrival_prob(t, config, rush=None):
    r0, r1 = rush if rush is not None else config["derived"]["rush_ticks"]
    d = config["derived"]
    if r0 <= t < r1:
        return d["p_arrival_rush"]
    else:
        return d["p_arrival_base"]


def drink_probs(config):
    return np.array([config["demand"]["drink_mix"][d] for d in DRINKS])


def sample_drink(rng, config):
    return str(rng.choice(DRINKS, p=drink_probs(config)))


def sample_type(rng, drink, config):
    return (
        "impatient"
        if rng.random() < config["demand"]["prior_impatient"][drink]
        else "patient"
    )


def sample_patience(rng, ptype, config):
    return int(rng.geometric(config["derived"]["hazard"][ptype]))


def generate_episode(rng, config, t_start=0, rush=None):
    arrivals = []
    for t in range(t_start, config["derived"]["T_END"]):
        if rng.random() < arrival_prob(t, config, rush):
            drink = sample_drink(rng, config)
            ptype = sample_type(rng, drink, config)
            patience = sample_patience(rng, ptype, config)
            arrivals.append(Arrival(t, drink, ptype, patience))
    return arrivals


def sample_rush(rng, config):
    d = config["derived"]
    if d["rush_start_ticks"] is None:
        return d["rush_ticks"]
    lo, hi = d["rush_start_ticks"]
    start = int(rng.integers(lo, hi + 1))
    return (start, start + d["rush_length_ticks"])
