"""
Stochastic demand model: who arrives when, what they order, and how patient they are.

Everything here is EXOGENOUS: it never depends on the policy's actions. The env calls
generate_episode once in reset() (and again from the current tick in reseed() for MCTS),
always with the exogenous stream from seeding.spawn_rngs(seed, 2)[0].

All numbers come from config["derived"] (see utils/config.py), never hard-coded.

Arrival (NamedTuple or frozen dataclass)
    tick      int   arrival tick
    drink     str   one of recipes.DRINKS
    ptype     str   "patient" | "impatient"   (HIDDEN: the env stores it as order._ptype)
    patience  int   ticks the customer is willing to wait (HIDDEN: order._patience)

arrival_prob(t, config) -> float
    p_arrival_rush if rush_ticks[0] <= t < rush_ticks[1] else p_arrival_base

drink_probs(config) -> np.ndarray
    [drink_mix[d] for d in DRINKS]  (ordered by DRINKS, never by YAML key order)

sample_drink(rng, config) -> str
    str(rng.choice(DRINKS, p=drink_probs(config)))

sample_type(rng, drink, config) -> str
    "impatient" with probability prior_impatient[drink], else "patient"

sample_patience(rng, ptype, config) -> int
    int(rng.geometric(hazard[ptype]))   support 1, 2, ...; mean 1/hazard (72 / 24 ticks = 6 / 2 min)

generate_episode(rng, config, t_start=0) -> list[Arrival]
    for t in range(t_start, T_END):
        if rng.random() < arrival_prob(t, config):     # at most one arrival per tick
            drink = sample_drink(...); ptype = sample_type(...); patience = sample_patience(...)
            append Arrival(t, drink, ptype, patience)
    returns arrivals sorted by tick (automatically, by construction)

Conventions (the env must follow them):
    - order ids are assigned by the env when a customer enters the queue (not here)
    - a customer abandons at tick arrival + patience if not delivered by then
    - balking (queue full) is decided by the env, not here

Expected numbers with the default config (use them for tests / sanity checks):
    customers per episode = 15 min * 0.8 + 20 min * 2.0 + 25 min * 0.8 = 72 on average
    drink shares ~ 0.25 each; impatient share per drink ~ prior_impatient[drink]
    mean patience ~ 72 ticks (patient), ~ 24 ticks (impatient)

Sanity check to document: the coffee dispenser is the bottleneck (~2.4 orders/min max);
target utilisation rho ~ 0.8-0.9 during the rush, otherwise all policies look the same.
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
