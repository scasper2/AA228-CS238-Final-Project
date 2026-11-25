import numpy as np

from barista.policies.base import Policy, make_policy
from barista.utils.seeding import make_rng, new_seed


class RolloutPolicy(Policy):
    name = "rollout"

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

        seeds = [new_seed(self.rng) for _ in range(self.K)]
        v = {a: np.array([self.value(env, a, s) for s in seeds]) for a in A}

        best, gain = b, 0.0
        for a in A:
            if a == b:
                continue
            d = v[a] - v[b]
            se = d.std(ddof=1) / np.sqrt(self.K) + 1e-9
            if d.mean() > self.z * se and d.mean() > gain:
                best, gain = a, d.mean()
        return best
