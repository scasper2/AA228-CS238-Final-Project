"""
Baseline policies.


GcMu is also the default rollout policy for MCTS, so keep it fast.
"""

from barista.policies.base import Policy
from barista.utils.seeding import make_rng


def advance_actions(env):
    """Valid advance(i) actions (i < N_MAX), i.e. without pre_shot and wait."""
    
    return [a for a in env.valid_actions() if a < env.N_MAX]


class RandomPolicy(Policy):
    name = "random"

    def __init__(self, config):
        super().__init__(config)     
        self.rng = make_rng(0)           

    def act(self, env):
       return int(self.rng.choice(env.valid_actions()))


class FIFO(Policy):
    name = "fifo"

    def act(self, env):
        A = advance_actions(env)
        return min(A) if A else env.WAIT


class GcMu(Policy):
    name = "gcmu"

    def act(self, env):
       A = advance_actions(env)
       if not A: return env.WAIT
       view = env.orders_view()
       return max(A, key=lambda a: (view[a]["wait"] / view[a]["remaining"], -a))