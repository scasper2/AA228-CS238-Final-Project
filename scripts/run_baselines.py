"""
Run all heuristic baselines (Random, FIFO, SJF, GcMu, Anticipatory) with CRN.

Usage idea:  python scripts/run_baselines.py --config configs/default.yaml --n-seeds 100
Output:      results/baselines/<timestamp>.csv + summary table printed to stdout

"""

import argparse
from barista.utils.config import load_config
from barista.utils.seeding import eval_seeds
from barista.evaluation.runner import evaluate, save_results
from barista.evaluation.metrics import summary

"""argumente:  --config  (Default "configs/default.yaml")
            --rush    (optional, float: overrides demand.rush_rate_per_min)
            --n-seeds (optional, int: only first n eval seeds)
"""
def main():
    parser = argparse.ArgumentParser(description="Run heuristic baselines with common random numbers.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--rush", type=float, default=None)       # e.g. --rush 1.6
    parser.add_argument("--n-seeds", type=int, default=None)      # e.g. --n-seeds 20
    args = parser.parse_args()

    overrides = {"demand.rush_rate_per_min": args.rush} if args.rush else None
    config    = load_config(args.config, overrides)
    seeds     = eval_seeds(config)[: args.n_seeds] 
    df        = evaluate(["random", "fifo", "gcmu", "shotqueue", "alwaysk", "rushk"], seeds, config)
    pfad      = save_results(df, "baselines")
    print(summary(df));  print("saved:", pfad)

if __name__ == "__main__":
    main()

