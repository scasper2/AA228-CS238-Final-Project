"""
Run all heuristic baselines (Random, FIFO, SJF, GcMu, Anticipatory) with CRN.

Usage idea:  python scripts/run_baselines.py --config configs/default.yaml --n-seeds 100
Output:      results/baselines/<timestamp>.csv + summary table printed to stdout

TODO
[ ] parse args, load config, build policies, call evaluation.runner.evaluate
[ ] print summary from evaluation.metrics
"""
