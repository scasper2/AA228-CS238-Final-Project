"""
Exact Bayes filter over the start tick of the rush (hidden-rush variant).

The belief is a weight per possible start tick, uniform at the beginning and updated every tick
with the likelihood of "a customer came" / "no customer came". With a fixed rush window
(demand.rush_start_range_min: null) there is one possible start and the belief is certain.

    update(t, arrived)        one filter step
    p_rush_now(t)             P(the rush is on at tick t)
    p_rush_within(t, h)       P(the rush is on at some tick in [t, t + h])
    expected_arrivals(t, h)   expected number of customers in the next h ticks
    sample(rng)               a rush window (start, end) drawn from the belief (used by env.reseed)
"""

import numpy as np


class RushBelief:
    def __init__(self, config):
        d = config["derived"]
        self.p_base, self.p_rush = d["p_arrival_base"], d["p_arrival_rush"]
        self.length = d["rush_length_ticks"]
        self.T_END = d["T_END"]
        if d["rush_start_ticks"] is None:
            self.starts = np.array([d["rush_ticks"][0]])
        else:
            lo, hi = d["rush_start_ticks"]
            self.starts = np.arange(lo, hi + 1)
        self.w = np.full(len(self.starts), 1 / len(self.starts))

    def _active(self, t):
        return (self.starts <= t) & (t < self.starts + self.length)

    def update(self, t, arrived):
        if t >= self.T_END:
            return
        p = np.where(self._active(t), self.p_rush, self.p_base)
        self.w *= p if arrived else (1 - p)
        self.w /= self.w.sum()

    def p_rush_now(self, t):
        return float(self.w[self._active(t)].sum())

    def p_rush_within(self, t, h):
        mask = (self.starts <= t + h) & (self.starts + self.length > t)
        return float(self.w[mask].sum())

    def expected_arrivals(self, t, h):
        total = 0.0
        for u in range(t + 1, t + h + 1):
            if u >= self.T_END:
                break
            total += float(
                (self.w * np.where(self._active(u), self.p_rush, self.p_base)).sum()
            )
        return total

    def sample(self, rng):
        if len(self.starts) == 1:
            return (int(self.starts[0]), int(self.starts[0]) + self.length)
        s = int(rng.choice(self.starts, p=self.w))
        return (s, s + self.length)
