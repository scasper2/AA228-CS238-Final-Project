"""
Rule-based policies.

    random     a random valid action
    fifo       advance the oldest order that can be advanced
    gcmu       generalized c-mu rule: largest wait / remaining processing time first
    shotqueue  pull a shot whenever more orders wait without a cup than shots are in the pipeline
    alwaysk    FIFO; when no order can be advanced, keep k = 2 shots on the shelf or brewing
    rushk      alwaysk, but shots only from lead_ticks before the known rush window to its end
    beliefk    alwaysk, but shots only while P(rush within lead_ticks) > threshold (hidden rush)

RushK is the base rule of the scenario rollout and the rollout policy of MCTS, so keep it fast.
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
        if not A:
            return env.WAIT
        view = env.orders_view()
        return max(A, key=lambda a: (view[a]["wait"] / view[a]["remaining"], -a))


def waiting_count(env):
    """Orders without a cup: not in a dispenser and not being delivered."""
    return sum(not o.in_dispenser() for o in env.orders)


def shots_in_pipeline(env):
    """Shots on the shelf plus the one being pulled right now."""
    return len(env.buffer) + sum(d.occupant == "SHOT" for d in env.dispensers)


class ShotQueue(Policy):
    name = "shotqueue"

    def act(self, env):
        A = env.valid_actions()
        if env.PRE_SHOT in A and waiting_count(env) > shots_in_pipeline(env):
            return env.PRE_SHOT
        else:
            A = advance_actions(env)
            return min(A) if A else env.WAIT


class AlwaysK(Policy):
    name = "alwaysk"
    k = 2

    def allowed(self, env):
        return True

    def act(self, env):
        A = advance_actions(env)
        if A:
            return min(A)
        elif (
            env.PRE_SHOT in env.valid_actions()
            and shots_in_pipeline(env) < self.k
            and self.allowed(env)
        ):
            return env.PRE_SHOT
        else:
            return env.WAIT


class RushK(AlwaysK):
    name = "rushk"
    lead_ticks = 24

    def allowed(self, env):
        r0, r1 = env.config["derived"]["rush_ticks"]
        return r0 - self.lead_ticks <= env.t < r1


class BeliefK(AlwaysK):
    name = "beliefk"
    k = 2
    lead_ticks = 12
    threshold = 0.2

    def allowed(self, env):
        return env.belief.p_rush_within(env.t, self.lead_ticks) > self.threshold
