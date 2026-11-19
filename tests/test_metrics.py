"""
Tests for barista.evaluation.metrics: per-episode metrics, the summary table and paired differences.
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from barista.evaluation.metrics import episode_metrics, paired_difference, summary
from barista.utils.config import load_config

DEFAULT = Path(__file__).parents[1] / "configs" / "default.yaml"


@pytest.fixture(scope="module")
def cfg():
    return load_config(DEFAULT)


def deliver(wait, t=100):
    return {"type": "deliver", "t": t, "order_id": 0, "wait": wait}


BALK = {"type": "balk", "t": 50, "order_id": -1, "wait": 0}
WASTE = {"type": "waste", "t": 60, "order_id": -1, "wait": 0}


# ---------------------------------------------------------------- episode_metrics
def test_episode_metrics_on_a_small_example(cfg):
    events = [deliver(12), deliver(24), BALK, WASTE]
    m = episode_metrics(events, -1.5, cfg)
    rw, tpm = cfg["reward"], cfg["derived"]["ticks_per_min"]
    assert m["delivered"] == 2
    assert m["mean_wait_min"] == pytest.approx(18 / tpm)
    assert m["p95_wait_min"] == pytest.approx(np.percentile([12, 24], 95) / tpm)
    assert m["wait_cost"] == pytest.approx(rw["alpha"] * (12 ** 2 + 24 ** 2))
    assert m["balk_rate"] == pytest.approx(1 / 3)
    assert m["waste"] == 1
    assert m["return"] == -1.5


def test_score_is_100_times_the_undiscounted_reward(cfg):
    events = [deliver(12), deliver(24), BALK, WASTE]
    rw = cfg["reward"]
    expected = 100 * (rw["R0"] * 2 - rw["alpha"] * (12 ** 2 + 24 ** 2) - rw["c_balk"] - rw["c_waste"])
    assert episode_metrics(events, 0.0, cfg)["score"] == pytest.approx(expected)


def test_episode_without_events(cfg):
    m = episode_metrics([], 0.0, cfg)
    assert m["delivered"] == 0 and m["waste"] == 0 and m["balk_rate"] == 0.0
    assert math.isnan(m["mean_wait_min"]) and math.isnan(m["p95_wait_min"])
    assert m["wait_cost"] == 0 and m["score"] == 0


# ---------------------------------------------------------------- summary
def test_summary_has_one_row_per_policy_and_one_column_per_metric():
    df = pd.DataFrame({"policy": ["a", "a", "b", "b"], "seed": [1, 2, 1, 2],
                       "score": [1.0, 3.0, 10.0, 10.0], "waste": [0, 2, 1, 1]})
    table = summary(df)
    assert list(table.index) == ["a", "b"] and list(table.columns) == ["score", "waste"]
    assert table.loc["a", "score"].startswith("2.0")            # mean of 1 and 3
    assert table.loc["b", "score"].startswith("10.0")


# ---------------------------------------------------------------- paired_difference
def toy_results():
    """Three policies on four seeds. 'b' is always 2 better than 'a'; 'c' is better on one seed only."""
    rows = []
    for seed, a in zip([1, 2, 3, 4], [10.0, 20.0, 30.0, 40.0]):
        rows.append({"policy": "a", "seed": seed, "score": a, "waste": 0})
        rows.append({"policy": "b", "seed": seed, "score": a + 2.0, "waste": 1})
        rows.append({"policy": "c", "seed": seed, "score": a + (8.0 if seed == 1 else -4.0), "waste": 3})
    return pd.DataFrame(rows)


def test_paired_difference_values():
    out = paired_difference(toy_results(), "a").set_index("policy")
    assert list(out.index) == ["b", "c"]                        # the reference itself is left out
    assert out.loc["b", "mean_diff"] == pytest.approx(2.0)
    assert out.loc["b", "ci95"] == pytest.approx(0.0)           # same customers, constant gap: no noise at all
    assert out.loc["b", "wins"] == pytest.approx(1.0)
    d = np.array([8.0, -4.0, -4.0, -4.0])
    assert out.loc["c", "mean_diff"] == pytest.approx(d.mean())
    assert out.loc["c", "ci95"] == pytest.approx(1.96 * d.std(ddof=1) / np.sqrt(4))
    assert out.loc["c", "wins"] == pytest.approx(0.25)


def test_paired_difference_is_tighter_than_the_unpaired_interval():
    df = toy_results()
    unpaired = 1.96 * df[df.policy == "b"].score.std() / np.sqrt(4)
    paired = paired_difference(df, "a").set_index("policy").loc["b", "ci95"]
    assert paired < unpaired


def test_paired_difference_for_another_metric_and_reference():
    out = paired_difference(toy_results(), "c", metric="waste").set_index("policy")
    assert list(out.index) == ["a", "b"]
    assert out.loc["a", "mean_diff"] == pytest.approx(-3.0)
    assert out.loc["b", "mean_diff"] == pytest.approx(-2.0)
