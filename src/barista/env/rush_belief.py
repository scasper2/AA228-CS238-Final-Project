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
