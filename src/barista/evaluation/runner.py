"""
Evaluation with common random numbers (CRN).

    for seed in seeds:
        for policy in policies:
            env.reset(seed)       # identical arrivals & hidden types for every policy
            run episode, collect events

TODO
[ ] run_episode(env, policy, seed) -> list of events + episode return
[ ] evaluate(policies, seeds, config) -> pandas DataFrame (one row per policy x seed)
[ ] save raw results to results/<experiment>/<timestamp>.csv
[ ] optional: multiprocessing over seeds (MCTS is slow)
"""
