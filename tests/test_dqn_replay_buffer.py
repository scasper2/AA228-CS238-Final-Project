"""
Tests for barista.policies.dqn.replay_buffer.ReplayBuffer.
Skipped when PyTorch is not installed.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from barista.policies.dqn.replay_buffer import ReplayBuffer  # noqa: E402

OBS, ACTIONS = 4, 3


def fill(buf, n, start=0):
    """Add n transitions whose fields all carry the same number i, so rows can be checked for consistency."""
    for i in range(start, start + n):
        buf.add(obs=np.full(OBS, i, dtype=np.float32), action=i % ACTIONS, reward=float(i),
                next_obs=np.full(OBS, i + 0.5, dtype=np.float32), done=(i % 2 == 0), tau=i + 1,
                next_mask=np.array([True, i % 2 == 0, False]))


def test_length_grows_and_stops_at_capacity():
    buf = ReplayBuffer(capacity=5, obs_dim=OBS, n_actions=ACTIONS)
    assert len(buf) == 0
    fill(buf, 3)
    assert len(buf) == 3
    fill(buf, 10, start=3)
    assert len(buf) == 5


def test_oldest_entries_are_overwritten():
    buf = ReplayBuffer(capacity=3, obs_dim=OBS, n_actions=ACTIONS)
    fill(buf, 5)
    assert sorted(buf.reward.tolist()) == [2.0, 3.0, 4.0]       # 0 and 1 are gone


def test_sample_shapes_and_dtypes():
    buf = ReplayBuffer(capacity=50, obs_dim=OBS, n_actions=ACTIONS)
    fill(buf, 20)
    batch = buf.sample(8)
    assert set(batch) == {"obs", "action", "reward", "next_obs", "done", "tau", "next_mask"}
    assert batch["obs"].shape == (8, OBS) and batch["obs"].dtype == torch.float32
    assert batch["next_obs"].shape == (8, OBS) and batch["next_obs"].dtype == torch.float32
    assert batch["action"].shape == (8,) and batch["action"].dtype == torch.int64
    assert batch["reward"].shape == (8,) and batch["reward"].dtype == torch.float32
    assert batch["done"].shape == (8,) and batch["done"].dtype == torch.bool
    assert batch["tau"].shape == (8,) and batch["tau"].dtype == torch.int64
    assert batch["next_mask"].shape == (8, ACTIONS) and batch["next_mask"].dtype == torch.bool


def test_sample_never_returns_unused_rows():
    buf = ReplayBuffer(capacity=1000, obs_dim=OBS, n_actions=ACTIONS)
    fill(buf, 2, start=7)                                       # rewards 7 and 8 only
    batch = buf.sample(500)
    assert set(batch["reward"].tolist()) == {7.0, 8.0}


def test_fields_of_one_row_belong_together():
    buf = ReplayBuffer(capacity=100, obs_dim=OBS, n_actions=ACTIONS)
    fill(buf, 60)
    batch = buf.sample(200)
    i = batch["reward"]                                         # the number every field was built from
    assert torch.equal(batch["obs"][:, 0], i)
    assert torch.equal(batch["next_obs"][:, 0], i + 0.5)
    assert torch.equal(batch["action"], i.long() % ACTIONS)
    assert torch.equal(batch["tau"], i.long() + 1)
    assert torch.equal(batch["done"], i.long() % 2 == 0)
    assert torch.equal(batch["next_mask"][:, 1], i.long() % 2 == 0)
    assert batch["next_mask"][:, 0].all() and not batch["next_mask"][:, 2].any()


def test_same_seed_gives_the_same_samples():
    a = ReplayBuffer(capacity=100, obs_dim=OBS, n_actions=ACTIONS, seed=3)
    b = ReplayBuffer(capacity=100, obs_dim=OBS, n_actions=ACTIONS, seed=3)
    c = ReplayBuffer(capacity=100, obs_dim=OBS, n_actions=ACTIONS, seed=4)
    for buf in (a, b, c):
        fill(buf, 50)
    ra, rb, rc = (buf.sample(32)["reward"] for buf in (a, b, c))
    assert torch.equal(ra, rb)
    assert not torch.equal(ra, rc)


def test_a_batch_is_a_copy():
    buf = ReplayBuffer(capacity=4, obs_dim=OBS, n_actions=ACTIONS)
    fill(buf, 4)
    batch = buf.sample(16)
    before = {k: v.clone() for k, v in batch.items()}
    fill(buf, 4, start=100)                                     # overwrite the whole buffer
    assert all(torch.equal(batch[k], before[k]) for k in batch)
