"""
Seeding helpers: reproducibility and common random numbers (CRN).

make_rng(seed) -> np.random.Generator
    np.random.default_rng(seed). Always pass Generators around; never use the global np.random.*.
    The env draws the whole arrival stream of an episode from make_rng(seed) in reset(), and
    nothing else is random, so the same seed gives every policy the same customers.

spawn_rngs(seed, n) -> list of n independent np.random.Generator
    From np.random.SeedSequence(seed).spawn(n). Not used by the env (there is no action noise).

seed_everything(seed) -> None
    Seeds Python's random, the legacy global np.random and torch (if importable).
    Called once at the start of DQN training.

eval_seeds(config) -> list[int]
    range(seed_offset, seed_offset + n_seeds) from config["evaluation"]   [1000 ... 1099]

train_seed(i) -> int
    Seed of training episode i, disjoint from the evaluation seeds: 1_000_000 + i.

new_seed(rng) -> int
    Fresh seed for a planner's simulation (env.reseed), drawn from the planner's own rng.
"""

import random
import numpy as np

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
    
