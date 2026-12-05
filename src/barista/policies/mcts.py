"""
Open-loop UCT (Kocsis & Szepesvári 2006) with root sampling of hidden types.

Nodes are keyed by action sequences h; every iteration re-simulates from a fresh clone
with new randomness, so no explicit chance nodes are needed.

Per decision:
    for n_iter iterations:
        sim = env.clone()
        sim.reseed(new seed)                 # new FUTURE arrivals
        sim.resample_hidden_types(rng)       # POMDP part: types + residual patience from beliefs
        simulate(sim, h=(), t_end)
    return argmax_a Q[((), a)] over env.valid_actions()

simulate(sim, h, d):
    leaf (Nh[h] == 0)  -> expand and return rollout(sim, d) with GcMu
    else               -> untried valid action first, otherwise UCB1:
                          Q[h,a] + c * sqrt(log Nh[h] / N[h,a])
    q = R + gamma**tau * simulate(sim, h + (a,), d - 1)
    incremental mean update of Q[h,a]; increment N[h,a], Nh[h]
"""

import math
from collections import defaultdict

from barista.policies.base import Policy, make_policy
from barista.utils.seeding import make_rng, new_seed


class MCTSPolicy(Policy):
    name = "mcts"

    def __init__(self, config):
        super().__init__(config)
        m = config["mcts"]
        self.n_iter = m["n_iter"]
        self.horizon = m["horizon_ticks"]
        self.K = m["scenarios"]
        self.c = m["c"]
        self.gamma = config["time"]["gamma"]
        self.rollout_policy = make_policy(m["rollout"], config)
        self.rng = make_rng(0)

    def reset(self):
        self.rng = make_rng(0)

    def act(self, env):
        self.N = defaultdict(int)
        self.Q = defaultdict(float)
        self.Nh = defaultdict(int)
        self.Nh[()] = 1
        t_end = env.t + self.horizon
        seeds = [new_seed(self.rng) for _ in range(self.K)]
        for i in range(self.n_iter):
            sim = env.clone()
            sim.reseed(seeds[i % self.K] if self.K else new_seed(self.rng))
            self.simulate(sim, (), t_end)
        tried = [a for a in env.valid_actions() if self.N[((), a)] > 0]
        return max(tried, key=lambda a: self.Q[((), a)])

    def simulate(self, sim, h, t_end):
        if sim.t >= t_end or sim.done():
            return 0.0
        if self.Nh[h] == 0:
            self.Nh[h] = 1
            return self.rollout(sim, t_end)
        A = sim.valid_actions()
        untried = [a for a in A if self.N[(h, a)] == 0]
        if untried:
            a = int(self.rng.choice(untried))
        else:
            a = max(
                A,
                key=lambda a: self.Q[(h, a)]
                + self.c * math.sqrt(math.log(self.Nh[h]) / self.N[(h, a)]),
            )
        _, R, done, info = sim.step(a)
        q = R + self.gamma ** info["tau"] * self.simulate(sim, h + (a,), t_end)
        self.N[(h, a)] += 1
        self.Nh[h] += 1
        self.Q[(h, a)] += (q - self.Q[(h, a)]) / self.N[(h, a)]
        return q

    def rollout(self, sim, t_end):
        G, disc = 0.0, 1.0
        while sim.t < t_end and not sim.done():
            _, R, _, info = sim.step(self.rollout_policy.act(sim))
            G += disc * R
            disc *= self.gamma ** info["tau"]
        return G
