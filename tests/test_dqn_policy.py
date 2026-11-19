"""
Tests for saving / loading a DQNAgent and for DQNPolicy (the trained agent inside the evaluation).
Skipped when PyTorch is not installed. Checkpoints are written to pytest's tmp_path only.
"""
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from barista.env.cafe_env import CafeEnv  # noqa: E402
from barista.env.observation import encode, mask  # noqa: E402
from barista.evaluation.runner import run_episode  # noqa: E402
from barista.policies.base import make_policy  # noqa: E402
from barista.policies.dqn.agent import DQNAgent, DQNPolicy  # noqa: E402
from barista.utils.config import load_config  # noqa: E402

DEFAULT = Path(__file__).parents[1] / "configs" / "default.yaml"
SHORT = {"time.episode_minutes": 20, "demand.rush_window_min": [8, 14]}


def config_with_checkpoint(path):
    return load_config(DEFAULT, {**SHORT, "dqn.checkpoint": str(path)})


def same_weights(a, b):
    return all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))


# ---------------------------------------------------------------- save / load
def test_save_creates_missing_folders(tmp_path):
    path = tmp_path / "runs" / "a" / "agent.pt"
    DQNAgent(load_config(DEFAULT)).save(path)
    assert path.exists()


def test_load_restores_both_networks_and_the_update_counter(tmp_path):
    cfg = load_config(DEFAULT)
    torch.manual_seed(1)
    trained = DQNAgent(cfg)
    trained.updates = 1234
    trained.save(tmp_path / "agent.pt")

    torch.manual_seed(2)
    fresh = DQNAgent(cfg)
    assert not same_weights(fresh.online, trained.online)        # different random start
    fresh.load(tmp_path / "agent.pt")
    assert same_weights(fresh.online, trained.online)
    assert same_weights(fresh.target, trained.online)
    assert fresh.updates == 1234


def test_loaded_agent_acts_like_the_saved_one(tmp_path):
    cfg = load_config(DEFAULT)
    torch.manual_seed(3)
    saved = DQNAgent(cfg)
    saved.save(tmp_path / "agent.pt")
    loaded = DQNAgent(cfg)
    loaded.load(tmp_path / "agent.pt")
    env = CafeEnv(cfg)
    env.reset(1000)
    for _ in range(100):
        if env.done():
            break
        action = saved.act(encode(env), mask(env))
        assert loaded.act(encode(env), mask(env)) == action
        env.step(action)


# ---------------------------------------------------------------- DQNPolicy
def test_policy_without_checkpoint_fails_with_a_clear_message(tmp_path):
    cfg = config_with_checkpoint(tmp_path / "missing.pt")
    with pytest.raises(FileNotFoundError, match="train_dqn"):
        DQNPolicy(cfg)


def test_policy_is_available_through_make_policy(tmp_path):
    cfg = config_with_checkpoint(tmp_path / "best.pt")
    DQNAgent(cfg).save(cfg["dqn"]["checkpoint"])
    policy = make_policy("dqn", cfg)
    assert isinstance(policy, DQNPolicy) and policy.name == "dqn"


def test_policy_plays_whole_episodes_with_valid_actions(tmp_path):
    cfg = config_with_checkpoint(tmp_path / "best.pt")
    torch.manual_seed(4)
    DQNAgent(cfg).save(cfg["dqn"]["checkpoint"])
    policy = make_policy("dqn", cfg)
    env = CafeEnv(cfg)
    env.reset(1001)
    steps = 0
    while not env.done():
        action = policy.act(env)
        assert action in env.valid_actions()
        env.step(action)
        steps += 1
    assert steps > 0


def test_policy_is_greedy_and_therefore_reproducible(tmp_path):
    cfg = config_with_checkpoint(tmp_path / "best.pt")
    torch.manual_seed(5)
    DQNAgent(cfg).save(cfg["dqn"]["checkpoint"])
    first = run_episode(CafeEnv(cfg), make_policy("dqn", cfg), 1002)
    second = run_episode(CafeEnv(cfg), make_policy("dqn", cfg), 1002)
    assert first == second
