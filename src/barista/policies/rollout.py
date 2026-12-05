"""
Scenario rollout on top of a base rule (rollout.base, RushK in the report).

At a decision point with several valid actions:
    b = action of the base rule, C = other valid actions the variant may deviate to
    draw K scenario seeds; for every a in C + [b] and every seed:
        clone the env, reseed the future arrivals, take a, then follow the base rule until
        horizon_ticks after the decision; value = discounted reward
    deviate to the a with the largest mean paired difference to b, but only if that mean
    exceeds z standard errors; otherwise return b

All candidates see the same K futures (common random numbers).

    rollout        may deviate to any valid action
    rollout_shot   may deviate only to pre_shot
    rollout_order  may deviate only to advancing another order
"""

import numpy as np

from barista.policies.base import Policy, make_policy
from barista.utils.seeding import make_rng, new_seed


class RolloutPolicy(Policy):
    name = "rollout"
    deviate = "all"  # all | shot | order

    def __init__(self, config):
        super().__init__(config)
        r = config["rollout"]
        self.base = make_policy(r["base"], config)
        self.K = r["scenarios"]
        self.horizon = r["horizon_ticks"]
        self.z = r["z"]
        self.gamma = config["time"]["gamma"]
        self.rng = make_rng(0)

    def reset(self):
        self.rng = make_rng(0)

    def value(self, env, a, seed):
        sim = env.clone()
        sim.reseed(seed)
        t_end = env.t + self.horizon
        _, R, _, info = sim.step(a)
        G, disc = R, self.gamma ** info["tau"]
        while sim.t < t_end and not sim.done():
            _, R, _, info = sim.step(self.base.act(sim))
            G += disc * R
            disc *= self.gamma ** info["tau"]
        return G

    def act(self, env):
        A = env.valid_actions()
        b = self.base.act(env)
        if len(A) == 1:
            return A[0]
        C = [a for a in A if a != b and self.may_deviate(env, a)]
        if not C:
            return b
        seeds = [new_seed(self.rng) for _ in range(self.K)]
        v = {a: np.array([self.value(env, a, s) for s in seeds]) for a in C + [b]}

        best, gain = b, 0.0
        for a in C:
            d = v[a] - v[b]
            se = d.std(ddof=1) / np.sqrt(self.K) + 1e-9
            if d.mean() > self.z * se and d.mean() > gain:
                best, gain = a, d.mean()
        return best

    def may_deviate(self, env, a):
        if self.deviate == "shot":
            return a == env.PRE_SHOT
        if self.deviate == "order":
            return a < env.N_MAX
        return True


class RolloutShot(RolloutPolicy):
    name = "rollout_shot"
    deviate = "shot"


class RolloutOrder(RolloutPolicy):
    name = "rollout_order"
    deviate = "order"
