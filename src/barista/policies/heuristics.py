"""
Baseline policies.

TODO
[ ] RandomPolicy:  uniform over valid actions (sanity check / lower bound)
[ ] FIFO:          among valid advance(i), pick the oldest arrival; else wait
[ ] SJF:           pick valid advance(i) with smallest remaining processing time
[ ] GcMu (Van Mieghem 1995): pick valid advance(i) maximizing
                   C'(w_i) * mu_i = 2*alpha*w_i / remaining_time_i
[ ] Anticipatory:  GcMu, but pull a shot (pre_shot) when the arm is idle and len(buffer) < k
                   -> isolates the value of anticipation without any learning

GcMu is also the default rollout policy for MCTS, so keep it fast.
"""
