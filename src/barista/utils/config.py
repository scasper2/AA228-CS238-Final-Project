"""
Config loading: one place that turns configs/*.yaml into everything the env needs.

load_config(path, overrides=None) -> dict
    1. yaml.safe_load the file
    2. apply overrides, e.g. {"demand.rush_rate_per_min": 3.0}  (dotted keys; unknown key -> KeyError)
    3. validate (ValueError with a clear message)
    4. add config["derived"] (the raw sections are not edited)

Derived values (default.yaml in brackets):
    ticks_per_min      = 60 / dt_seconds                              [12]
    T_END              = episode_minutes * ticks_per_min              [720]
    rush_ticks         = rush_window_min * ticks_per_min              [(180, 420)]
    rush_length_ticks  = length of the rush window in ticks           [240]
    rush_start_ticks   = rush_start_range_min in ticks, or None       [None = fixed window]
    p_arrival_base     = base_rate_per_min / ticks_per_min            [0.0667]  per-tick Bernoulli
    p_arrival_rush     = rush_rate_per_min / ticks_per_min            [0.1667]
    n_actions          = n_max_orders + 2                             [8]
    reward_scale       = 1 / c_abandon                                [0.2]
    hazard[type]       = 1 / (patience_mean_min[type] * ticks_per_min); legacy, see below
    (obs_dim is not derived here: observation.py owns the encoding)

Validation:
    - drink_mix (and the legacy prior_impatient) have exactly the drinks in recipes.DRINKS
    - drink_mix sums to 1 (tolerance 1e-6)
    - the rush window, and the range of hidden rush starts, lie inside the episode
    - dt_seconds divides 60; all tick counts, n_coffee_machines and n_arms are positive integers
    - 0 < p_arrival_* < 1, 0 < hazard < 1

Legacy keys:
    - demand.patience_mean_min, demand.prior_impatient: the env ignores patience, but
      demand.generate_episode still draws a type and a patience per customer. Do not remove or
      change them: the draws are part of the random stream, so the customers of a seed could change.
    - cafe.dispense_noise, cafe.n_arms (the env has one arm), mcts.root_sampling: no effect.
"""

import yaml

from barista.env.recipes import DRINKS


def check_drinks(d, name):
    """Raise if the dict `d` does not have exactly the drinks in DRINKS as keys."""
    if set(d) != set(DRINKS):
        missing = set(DRINKS) - set(d)
        too_many = set(d) - set(DRINKS)
        raise ValueError(f"{name}: missing {missing}, unknown {too_many}")


def check_positive_int(value, name):
    """Raise if `value` is not a positive integer (tick counts)."""
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(
            f"{name} must be a positive integer number of ticks, got {value!r}"
        )


def check_probability(value, name):
    """Raise if `value` is not strictly between 0 and 1 (per-tick probabilities)."""
    if not 0 < value < 1:
        raise ValueError(
            f"{name} must lie in (0, 1), got {value} (choose a smaller dt or rate)"
        )


def load_config(path, overrides: dict = None):
    config = yaml.safe_load(open(path))

    # 1) overrides (dotted keys)
    if overrides is not None:
        for key, value in overrides.items():
            *head, last = key.split(".")
            p = config
            for part in head:
                p = p[part]
            if last not in p:
                raise KeyError(f"unknown config key: {key}")
            p[last] = value

    # 2) structural checks
    check_drinks(config["demand"]["drink_mix"], "drink_mix")
    check_drinks(config["demand"]["prior_impatient"], "prior_impatient")

    if abs(sum(config["demand"]["drink_mix"].values()) - 1.0) > 1e-6:
        raise ValueError("drink_mix should be approximately 1.0")

    start, end = config["demand"]["rush_window_min"]
    if not (0 <= start < end <= config["time"]["episode_minutes"]):
        raise ValueError("Rush window not in episode")

    start_range = config["demand"]["rush_start_range_min"]
    if start_range is not None:
        lo, hi = start_range
        if not (
            0 <= lo <= hi and hi + (end - start) <= config["time"]["episode_minutes"]
        ):
            raise ValueError("rush_start_range_min does not fit into the episode")

    check_positive_int(config["time"]["dt_seconds"], "time.dt_seconds")
    if 60 % config["time"]["dt_seconds"] != 0:
        raise ValueError("dt has to be an integer divisor of 60")

    cafe = config["cafe"]
    for drink_dispenser, ticks in cafe["dispense_ticks"].items():
        check_positive_int(ticks, f"cafe.dispense_ticks.{drink_dispenser}")
    for key in [
        "move_ticks",
        "deliver_ticks",
        "shot_expiry_ticks",
        "n_coffee_machines",
        "n_arms",
    ]:
        check_positive_int(cafe[key], f"cafe.{key}")

    # 3) derived values
    tpm = 60 // config["time"]["dt_seconds"]
    ep_min = config["time"]["episode_minutes"]
    rush_win = config["demand"]["rush_window_min"]

    config["derived"] = {
        "ticks_per_min": tpm,
        "T_END": ep_min * tpm,
        "rush_ticks": (rush_win[0] * tpm, rush_win[1] * tpm),
        "p_arrival_base": config["demand"]["base_rate_per_min"] / tpm,
        "p_arrival_rush": config["demand"]["rush_rate_per_min"] / tpm,
        "hazard": {
            typ: 1 / (mean * tpm)
            for typ, mean in config["demand"]["patience_mean_min"].items()
        },
        "n_actions": cafe["n_max_orders"] + 2,
        "reward_scale": 1 / config["reward"]["c_abandon"],
        "rush_start_ticks": (
            None
            if start_range is None
            else (start_range[0] * tpm, start_range[1] * tpm)
        ),
        "rush_length_ticks": (rush_win[1] - rush_win[0]) * tpm,
    }

    # 4) numeric checks (need tpm, so they come after the derived values)
    derived = config["derived"]
    check_probability(derived["p_arrival_base"], "p_arrival_base")
    check_probability(derived["p_arrival_rush"], "p_arrival_rush")
    for typ, h in derived["hazard"].items():
        check_probability(h, f"hazard[{typ}]")

    return config
