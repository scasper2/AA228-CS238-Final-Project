"""
Observation encoding for learning agents (DQN) and the action mask.

Fixed-length float32 vector; order slots sorted by arrival (slot i = action advance(i)):
  per slot (N_MAX x 9): occupied, drink one-hot (4), cup in a dispenser, step / len(recipe),
                        remaining time of the current step / scale, wait / 6 min (capped at 1.5)
  per unit (x 2):       occupied, remaining time / scale     (scale = longest dispense + 2 * MOVE)
  per shelf place:      freshness of the shot, 1 - age / TAU (0 if empty)
  global (3):           a shot is brewing, t / T_END (capped at 1.5),
                        expected arrival rate under env.belief / rush rate (0 after T_END)

Length: 67 with one coffee machine, 69 with two (two numbers per extra machine).
"""

import numpy as np

from barista.env.recipes import DISPENSER, DRINKS, RECIPES
from barista.env.demand import arrival_prob

SLOT_FEATURES = 5 + len(DRINKS)


def obs_dim(config):
    """Length of the observation vector."""
    return (
        config["cafe"]["n_max_orders"] * SLOT_FEATURES
        + 2 * (len(DISPENSER) + config["cafe"]["n_coffee_machines"] - 1)
        + config["cafe"]["shot_buffer_max"]
        + 3
    )


def encode(env):
    """Observation of the current state as a float32 vector of length obs_dim(env.config)."""
    v = []
    t = env.t
    tpm = env.config["derived"]["ticks_per_min"]
    scale = max(env.dispense) + 2 * env.MOVE
    for i in range(env.N_MAX):
        if i >= len(env.orders):
            v.extend([0.0] * SLOT_FEATURES)
            continue
        o = env.orders[i]
        recipe = RECIPES[o.drink]
        v.append(1.0)
        for d in DRINKS:
            v.append(1.0 if d == o.drink else 0.0)
        v.append(1.0 if o.in_dispenser() else 0.0)
        v.append(o.step / len(recipe))
        if o.in_dispenser():
            v.append(max(0, o.ready_at - t) / scale)
        else:
            v.append(0.0)
        v.append(min(o.wait(t) / (6 * tpm), 1.5))

    for d in env.dispensers:
        if d.occupant is None:
            v.extend([0.0, 0.0])
        else:
            v.append(1.0)
            v.append(max(0, d.busy_until - t) / scale)

    shots = list(env.buffer.created)
    for j in range(env.B_MAX):
        if j < len(shots):
            v.append(max(0.0, 1 - (t - shots[j]) / env.TAU))
        else:
            v.append(0.0)

    v.append(1.0 if any(d.occupant == "SHOT" for d in env.dispensers) else 0.0)
    v.append(min(t / env.T_END, 1.5))
    if t < env.T_END:
        d = env.config["derived"]
        expected = d["p_arrival_base"] + (
            d["p_arrival_rush"] - d["p_arrival_base"]
        ) * env.belief.p_rush_now(t)
        v.append(expected / d["p_arrival_rush"])
    else:
        v.append(0.0)
    return np.array(v, dtype=np.float32)


def mask(env):
    """Boolean mask of valid actions, same order as the action space."""
    return env.valid_mask()
