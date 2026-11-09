"""
Evaluate MCTS (optionally several n_iter values) on the evaluation seeds.

Usage idea:  python scripts/run_mcts.py --config configs/default.yaml --n-iter 50 100 300
Output:      results/mcts/<timestamp>.csv (incl. planning time per decision)

TODO
[ ] loop over n_iter values and the root-sampling on/off flag
"""
