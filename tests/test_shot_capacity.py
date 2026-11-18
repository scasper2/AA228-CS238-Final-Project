"""
Model change 1: pre-pulled shots must not add machine capacity.

A finished shot needs one more tick to reach the shelf, so the coffee machine has the same cycle
with shots as with cups. In a saturated café, routing every coffee through shots (ShotQueue) must
therefore not deliver more drinks than plain FIFO. Before the change it delivered about 17 % more.
"""
from pathlib import Path

from barista.env.cafe_env import CafeEnv
from barista.evaluation.runner import run_episode
from barista.policies.base import make_policy
from barista.utils.config import load_config

DEFAULT = Path(__file__).parents[1] / "configs" / "default.yaml"
SATURATED = {"demand.base_rate_per_min": 6.0, "demand.rush_rate_per_min": 6.0,
             "time.episode_minutes": 30, "demand.rush_window_min": [5, 10]}


def delivered_during_shift(cfg, name, seed):
    env = CafeEnv(cfg)
    _, events = run_episode(env, make_policy(name, cfg), seed)
    return sum(e["type"] == "deliver" and e["t"] <= env.T_END for e in events)


def test_shots_do_not_add_capacity():
    cfg = load_config(DEFAULT, SATURATED)
    for seed in range(1000, 1005):
        fifo = delivered_during_shift(cfg, "fifo", seed)
        shots = delivered_during_shift(cfg, "shotqueue", seed)
        assert fifo >= 45                 # the café really is saturated (about 1.7 drinks per minute)
        assert shots <= fifo + 1
