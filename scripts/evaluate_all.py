"""
Evaluate any set of policies on a range of seeds (same customers for every policy).

    python scripts/evaluate_all.py --config configs/two_machines.yaml --name two_main --policies rushk rollout mcts --seeds 1030 1100
        (seeds 1030..1099)
    python scripts/evaluate_all.py --name two_main --merge       # tables for results/two_main/

Every finished shift is appended at once to results/<name>/<timestamp>_<start>-<end>.csv, with the
metrics of evaluation/metrics.py, the number of decisions and the planning time per decision, so
several processes can share one experiment. --merge reads all CSVs of the experiment, keeps the
seeds every policy has, and prints the summary, the paired differences to --reference (default
rushk) and the mean planning times. --hidden switches the hidden rush on.
"""

import argparse
import csv
from datetime import datetime
from pathlib import Path
from time import perf_counter

import pandas as pd

from barista.env.cafe_env import CafeEnv
from barista.evaluation.metrics import episode_metrics, paired_difference, summary
from barista.evaluation.runner import run_episode
from barista.policies.base import make_policy
from barista.utils.config import load_config


def main():
    parser = argparse.ArgumentParser(description="Evaluate all")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--name", required=True)
    parser.add_argument("--policies", nargs="+", default=[])
    parser.add_argument("--seeds", nargs=2, type=int, metavar=("START", "END"))
    parser.add_argument("--hidden", action="store_true")
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--reference", default="rushk")
    args = parser.parse_args()
    if args.merge:
        merge(args)
    else:
        run(args)


class Timed:
    def __init__(self, policy):
        self.policy = policy
        self.calls = 0
        self.seconds = 0.0

    def reset(self):
        self.policy.reset()

    def act(self, env):
        t0 = perf_counter()
        a = self.policy.act(env)
        self.seconds += perf_counter() - t0
        self.calls += 1
        return a


def run(args):
    overrides = {"demand.rush_start_range_min": [10, 30]} if args.hidden else None
    cfg = load_config(args.config, overrides)
    folder = Path("results") / args.name
    folder.mkdir(parents=True, exist_ok=True)
    path = (
        folder / f"{datetime.now():%Y%m%d-%H%M%S}_{args.seeds[0]}-{args.seeds[1]}.csv"
    )

    for seed in range(args.seeds[0], args.seeds[1]):
        for name in args.policies:
            policy = Timed(make_policy(name, cfg))
            G, events = run_episode(CafeEnv(cfg), policy, seed)
            row = {
                "policy": name,
                "seed": seed,
                **episode_metrics(events, G, cfg),
                "decisions": policy.calls,
                "sec_per_decision": policy.seconds / max(policy.calls, 1),
            }
            new = not path.exists()
            with open(path, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(row))
                if new:
                    writer.writeheader()
                writer.writerow(row)
            print(name, seed, row["score"], flush=True)


def merge(args):
    files = sorted((Path("results") / args.name).glob("*.csv"))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df.drop_duplicates(["policy", "seed"], keep="last")
    n = df.policy.nunique()
    df = df.groupby("seed").filter(lambda g: len(g) == n)
    print(df.seed.nunique(), "Seeds")
    print(summary(df).to_string())
    for metric in ("score", "balk_rate", "waste"):
        print(paired_difference(df, args.reference, metric=metric))
    print(df.groupby("policy").sec_per_decision.mean() * 1000)


if __name__ == "__main__":
    main()
