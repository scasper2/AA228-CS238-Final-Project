"""
Open-loop UCT (Kocsis & Szepesvári 2006) with root sampling of hidden types.

Nodes are keyed by action sequences h; every iteration re-simulates from a fresh clone
with new randomness, so no explicit chance nodes are needed.

Per decision:
    for n_iter iterations:
        sim = env.clone()
        sim.reseed(new seed)                 # new FUTURE arrivals
        sim.resample_hidden_types(rng)       # POMDP part: types + residual patience from beliefs
        simulate(sim, h=(), depth)
    return argmax_a Q[((), a)] over env.valid_actions()

simulate(sim, h, d):
    leaf (Nh[h] == 0)  -> expand and return rollout(sim, d) with GcMu
    else               -> untried valid action first, otherwise UCB1:
                          Q[h,a] + c * sqrt(log Nh[h] / N[h,a])
    q = R + gamma**tau * simulate(sim, h + (a,), d - 1)
    incremental mean update of Q[h,a]; increment N[h,a], Nh[h]

TODO
[ ] tables N, Q, Nh (dicts keyed by (h, a) and h)
[ ] valid-action filtering per node (valid set can differ between samples)
[ ] rollout with GcMu and discount gamma**tau
[ ] hyperparameters from config: n_iter, depth, c (scale c to reward magnitude!)
[ ] flag to disable root sampling (for the value-of-information ablation)
[ ] record planning time per decision
"""
