"""
Run the rule-based baselines (random, fifo, gcmu, shotqueue, alwaysk, rushk) on the evaluation
seeds of the config, with common random numbers.

    python scripts/run_baselines.py                                      # default.yaml, 100 seeds
    python scripts/run_baselines.py --config configs/two_machines.yaml
    python scripts/run_baselines.py --rush 1.6 --n-seeds 20              # other rush rate, first 20 seeds

Output: results/baselines/<timestamp>.csv and the summary table on the screen.
"""

import argparse
from barista.utils.config import load_config
from barista.utils.seeding import eval_seeds
from barista.evaluation.runner import evaluate, save_results
from barista.evaluation.metrics import summary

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

