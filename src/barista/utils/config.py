"""
Config loading: one place that turns configs/*.yaml into everything the env needs.

load_config(path, overrides=None) -> dict
    1. yaml.safe_load the file
    2. apply overrides, e.g. {"demand.rush_rate_per_min": 3.0}  (dotted keys; used by load sweeps)
    3. validate (raise ValueError with a clear message)
    4. add config["derived"] (never edit the raw sections, keep derived values separate)

Derived values (defaults in brackets):
    ticks_per_min    = 60 / dt_seconds                              [12]
    T_END            = episode_minutes * ticks_per_min              [720]
    rush_ticks       = rush_window_min * ticks_per_min              [(180, 420)]
    p_arrival_base   = base_rate_per_min / ticks_per_min            [0.0667]  per-tick Bernoulli
    p_arrival_rush   = rush_rate_per_min / ticks_per_min            [0.1667]
    hazard[type]     = 1 / (patience_mean_min[type] * ticks_per_min)  [patient 1/72, impatient 1/24]
    n_actions        = n_max_orders + 2                              [8]
    reward_scale     = 1 / c_abandon                                 [0.2]  env multiplies all rewards
    (obs_dim is NOT derived here: it is defined by observation.py, which owns the encoding)

Validation:
    - drink_mix and prior_impatient have exactly the drinks in recipes.DRINKS (catches typos)
    - drink_mix sums to 1 (tolerance 1e-6)
    - 0 < p_arrival_* < 1, 0 < hazard < 1
    - rush window lies inside the episode
    - all tick counts are positive integers

Tests (tests/test_config.py): the bracketed defaults above; an override changes the derived value
(rush 3.0 -> p_arrival_rush 0.25); a misspelled drink or a mix that does not sum to 1 raises ValueError.
"""
