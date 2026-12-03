"""
Tests for scripts/evaluate_all.py: run it like from the terminal (in a temporary folder), then --merge.
"""
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).parents[1]
SCRIPT = REPO / "scripts" / "evaluate_all.py"
TWO = REPO / "configs" / "two_machines.yaml"


def call(cwd, *argv):
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(REPO / "src"), os.environ.get("PYTHONPATH", "")])}
    done = subprocess.run([sys.executable, str(SCRIPT), *argv], cwd=cwd, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    """Two calls into the same experiment, as two terminals would do it."""
    cwd = tmp_path_factory.mktemp("evaluate_all")
    call(cwd, "--config", str(TWO), "--name", "exp", "--policies", "fifo", "rushk", "alwaysk", "--seeds", "1000", "1002")
    call(cwd, "--config", str(TWO), "--name", "exp", "--policies", "fifo", "rushk", "--seeds", "1002", "1004")
    return cwd


def test_every_episode_is_one_row_with_a_header(folder):
    files = sorted((folder / "results" / "exp").glob("*.csv"))
    assert len(files) == 2
    first, second = (pd.read_csv(f) for f in files)
    assert len(first) == 6 and len(second) == 4                          # seeds x policies
    for column in ("policy", "seed", "score", "balk_rate", "waste", "decisions", "sec_per_decision"):
        assert column in first.columns
    assert set(first.seed) == {1000, 1001} and set(second.seed) == {1002, 1003}   # END is exclusive
    assert (first.decisions > 0).all() and (first.sec_per_decision >= 0).all()


def test_scores_equal_the_normal_evaluation(folder):
    from barista.evaluation.runner import evaluate
    from barista.utils.config import load_config

    cfg = load_config(TWO)
    expected = evaluate(["fifo", "rushk", "alwaysk"], [1000, 1001], cfg).set_index(["policy", "seed"]).score
    got = pd.read_csv(sorted((folder / "results" / "exp").glob("*.csv"))[0]).set_index(["policy", "seed"]).score
    assert got.to_dict() == pytest.approx(expected.to_dict())


def test_merge_keeps_only_seeds_that_every_policy_has(folder):
    out = call(folder, "--name", "exp", "--merge")
    assert "2 Seeds" in out or "2 seeds" in out                         # alwaysk only ran on 1000 and 1001
    for name in ("fifo", "alwaysk"):
        assert name in out
    assert "mean_diff" in out                                           # paired differences to the reference


def test_merge_with_another_reference(folder):
    out = call(folder, "--name", "exp", "--merge", "--reference", "fifo")
    assert "rushk" in out and "mean_diff" in out


def test_hidden_switch_changes_the_customers(tmp_path):
    call(tmp_path, "--config", str(TWO), "--name", "a", "--policies", "fifo", "--seeds", "1000", "1001")
    call(tmp_path, "--config", str(TWO), "--name", "b", "--policies", "fifo", "--seeds", "1000", "1001", "--hidden")
    a = pd.read_csv(next((tmp_path / "results" / "a").glob("*.csv")))
    b = pd.read_csv(next((tmp_path / "results" / "b").glob("*.csv")))
    assert a.score[0] != b.score[0]
