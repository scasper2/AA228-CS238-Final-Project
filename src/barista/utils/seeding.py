import random
import numpy as np
"""
Seeding helpers: reproducibility and common random numbers (CRN).

make_rng(seed) -> np.random.Generator
    np.random.default_rng(seed). Always pass Generators around; never use the global np.random.*.

spawn_rngs(seed, n) -> list of n independent np.random.Generator
    Built from np.random.SeedSequence(seed).spawn(n). Same seed -> same n streams.
    The env uses two streams per episode (README, decision 3):
        streams[0] = exogenous   (arrivals, drinks, hidden types, patience)  -> demand.generate_episode
        streams[1] = action noise (dispense noise, later spills)
    Drawing from one stream never changes the other: that is what keeps arrivals identical
    across policies (CRN).

seed_everything(seed) -> None
    Seeds Python's random, the legacy global np.random, and torch (only if torch is importable).
    Used once at the start of DQN training scripts.

eval_seeds(config) -> list[int]
    list(range(seed_offset, seed_offset + n_seeds)) from config["evaluation"]   [1000 ... 1099]

train_seed(i) -> int
    Seed for training episode i, guaranteed disjoint from eval_seeds: 1_000_000 + i.

new_seed(rng) -> int
    int(rng.integers(2**32)): fresh seed for MCTS simulations (env.reseed) drawn from the planner's own rng.

Tests (tests/test_seeding.py):
    - same seed -> identical draws; different seeds -> different draws
    - spawn_rngs reproducible; the streams differ from each other
    - CRN property: drawing extra numbers from stream 1 leaves stream 0's draws unchanged
    - eval_seeds(default config) == list(range(1000, 1100)); no overlap with train seeds
    - seed_everything: random / np.random / torch give the same numbers after re-seeding
"""

def make_rng(seed):
    return np.random.default_rng(seed)

def spawn_rngs(seed, n):
    children = np.random.SeedSequence(seed).spawn(n)
    return [np.random.default_rng(k) for k in children]

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    try: import torch; torch.manual_seed(seed)
    except ImportError: pass

def eval_seeds(config):
    start = config["evaluation"]["seed_offset"]
    n = config["evaluation"]["n_seeds"]
    return list(range(start, start + n))

def train_seed(i):
    return 1000000 + i

def new_seed(rng):
    return int(rng.integers(2**32))
    
