"""
Tests for barista.utils.config.load_config (spec: docstring of src/barista/utils/config.py).

Bad configs are written to a temporary YAML file (pytest's tmp_path), so the real
configs/default.yaml is never modified.
"""
from pathlib import Path

import pytest
import yaml

from barista.utils.config import load_config

DEFAULT = Path(__file__).parents[1] / "configs" / "default.yaml"


def write_cfg(tmp_path, modify):
    """Load default.yaml, apply `modify(cfg)` in place, save to a temp file, return its path."""
    cfg = yaml.safe_load(open(DEFAULT))
    modify(cfg)
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


@pytest.fixture
def cfg():
    return load_config(DEFAULT)


# ---------------------------------------------------------------- structure
def test_returns_dict_with_raw_sections_and_derived(cfg):
    assert isinstance(cfg, dict)
    for section in ["time", "cafe", "demand", "reward", "derived"]:
        assert section in cfg


def test_raw_values_untouched(cfg):
    assert cfg["demand"]["rush_rate_per_min"] == 2.0
    assert cfg["time"]["dt_seconds"] == 5


def test_uses_given_path(tmp_path):
    path = write_cfg(tmp_path, lambda c: c["time"].update(episode_minutes=40))  # rush 15-35 still fits
    assert load_config(path)["derived"]["T_END"] == 480


# ---------------------------------------------------------------- derived defaults
def test_ticks_per_min(cfg):
    assert cfg["derived"]["ticks_per_min"] == 12


def test_T_END(cfg):
    assert cfg["derived"]["T_END"] == 720


def test_rush_ticks(cfg):
    assert tuple(cfg["derived"]["rush_ticks"]) == (180, 420)


def test_tick_values_are_ints(cfg):
    d = cfg["derived"]
    assert isinstance(d["ticks_per_min"], int)
    assert isinstance(d["T_END"], int)
    assert all(isinstance(x, int) for x in d["rush_ticks"])


def test_arrival_probabilities(cfg):
    assert cfg["derived"]["p_arrival_base"] == pytest.approx(0.8 / 12)
    assert cfg["derived"]["p_arrival_rush"] == pytest.approx(2.0 / 12)


def test_hazards(cfg):
    h = cfg["derived"]["hazard"]
    assert set(h) == {"patient", "impatient"}
    assert h["patient"] == pytest.approx(1 / 72)
    assert h["impatient"] == pytest.approx(1 / 24)


def test_n_actions(cfg):
    assert cfg["derived"]["n_actions"] == 8  # N_MAX advance actions + pre_shot + wait


def test_reward_scale(cfg):
    assert cfg["derived"]["reward_scale"] == pytest.approx(0.2)


# ---------------------------------------------------------------- overrides
def test_override_changes_raw_and_derived():
    c = load_config(DEFAULT, {"demand.rush_rate_per_min": 3.0})
    assert c["demand"]["rush_rate_per_min"] == 3.0
    assert c["derived"]["p_arrival_rush"] == pytest.approx(0.25)


def test_override_three_levels_deep():
    c = load_config(DEFAULT, {"cafe.dispense_ticks.coffee": 6})
    assert c["cafe"]["dispense_ticks"]["coffee"] == 6


def test_override_does_not_leak_into_next_load():
    load_config(DEFAULT, {"demand.rush_rate_per_min": 3.0})
    assert load_config(DEFAULT)["demand"]["rush_rate_per_min"] == 2.0


def test_override_unknown_key_raises():
    # a typo in a sweep script should fail loudly instead of silently doing nothing
    with pytest.raises((KeyError, ValueError)):
        load_config(DEFAULT, {"demand.rush_rate_per_mni": 3.0})


# ---------------------------------------------------------------- validation: drinks
def test_misspelled_drink_in_mix_raises(tmp_path):
    def modify(c):
        mix = c["demand"]["drink_mix"]
        mix["cappucino"] = mix.pop("cappuccino")
    with pytest.raises(ValueError, match="cappucino"):
        load_config(write_cfg(tmp_path, modify))


def test_missing_drink_in_prior_raises(tmp_path):
    path = write_cfg(tmp_path, lambda c: c["demand"]["prior_impatient"].pop("latte"))
    with pytest.raises(ValueError):
        load_config(path)


def test_mix_not_summing_to_one_raises(tmp_path):
    path = write_cfg(tmp_path, lambda c: c["demand"]["drink_mix"].update(espresso=0.5))
    with pytest.raises(ValueError):
        load_config(path)


def test_mix_tolerance_is_tight(tmp_path):
    # spec: tolerance 1e-6, so a sum of 1.001 must already fail
    path = write_cfg(tmp_path, lambda c: c["demand"]["drink_mix"].update(espresso=0.251))
    with pytest.raises(ValueError):
        load_config(path)


def test_mix_float_rounding_is_ok(tmp_path):
    # 0.1 + 0.2 + 0.3 + 0.4 = 1.0000000000000002 in floating point -> must NOT raise
    mix = {"espresso": 0.1, "americano": 0.2, "cappuccino": 0.3, "latte": 0.4}
    path = write_cfg(tmp_path, lambda c: c["demand"].update(drink_mix=mix))
    load_config(path)


# ---------------------------------------------------------------- validation: time / rates
def test_rush_window_outside_episode_raises(tmp_path):
    path = write_cfg(tmp_path, lambda c: c["demand"].update(rush_window_min=[50, 70]))
    with pytest.raises(ValueError):
        load_config(path)


def test_rush_window_start_after_end_raises(tmp_path):
    path = write_cfg(tmp_path, lambda c: c["demand"].update(rush_window_min=[35, 15]))
    with pytest.raises(ValueError):
        load_config(path)


def test_arrival_probability_above_one_raises(tmp_path):
    path = write_cfg(tmp_path, lambda c: c["demand"].update(rush_rate_per_min=20.0))  # p = 1.67
    with pytest.raises(ValueError):
        load_config(path)


def test_hazard_above_one_raises(tmp_path):
    def modify(c):
        c["demand"]["patience_mean_min"]["impatient"] = 0.05  # hazard = 1 / 0.6 > 1
    with pytest.raises(ValueError):
        load_config(write_cfg(tmp_path, modify))


def test_dt_not_dividing_a_minute_raises(tmp_path):
    path = write_cfg(tmp_path, lambda c: c["time"].update(dt_seconds=7))  # 60/7 ticks per minute
    with pytest.raises(ValueError):
        load_config(path)


def test_non_positive_tick_count_raises(tmp_path):
    path = write_cfg(tmp_path, lambda c: c["cafe"]["dispense_ticks"].update(coffee=0))
    with pytest.raises(ValueError):
        load_config(path)
