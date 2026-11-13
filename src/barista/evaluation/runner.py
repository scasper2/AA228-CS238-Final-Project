"""
Evaluation with common random numbers (CRN).

    for seed in seeds:
        for policy in policies:
            env.reset(seed)       # identical arrivals & hidden types for every policy
            run episode, collect events
"""
from datetime import datetime
from pathlib import Path

import pandas as pd

from barista.env.cafe_env import CafeEnv
from barista.evaluation.metrics import episode_metrics
from barista.policies.base import make_policy


def run_episode(env, policy, seed):
    """Play one full episode. Returns (discounted return G, list of all events)."""
    
    env.reset(seed)
    policy.reset()
    G, disc, events = 0.0, 1.0, []
    done = env.done()
    while not done:
        a = policy.act(env)
        _, R, done, info = env.step(a)
        G += disc * R
        disc *= env.gamma ** info["tau"]
        events.extend(info["events"])
    return G, events


def evaluate(policy_names, seeds, config):
    """Every policy on every seed (same seeds = same customers). One DataFrame row per (policy, seed)."""

    rows = []
    for seed in seeds:
        for name in policy_names:
            env = CafeEnv(config)
            policy = make_policy(name, config)
            G, events = run_episode(env, policy, seed)
            rows.append({"policy": name, "seed": seed, **episode_metrics(events, G, config)})
    return pd.DataFrame(rows)


def save_results(df, experiment, root="results"):
    """Write df to results/<experiment>/<YYYYmmdd-HHMMSS>.csv and return the path."""
    
    folder = Path(root) / experiment
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = folder / f"{stamp}.csv"
    df.to_csv(path, index=False)
    return path