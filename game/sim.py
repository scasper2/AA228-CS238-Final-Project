"""
Tick-level bridge between the game and the project's simulator (no pygame in this file).

The game never changes the rules. Every state change goes through CafeEnv:
    CafeEnv._apply(action)   one macro action (advance(i) or pre_shot), exactly what env.step() calls
    CafeEnv._tick()          one tick, exactly what env.step() calls
A tick in which nothing is applied is a WAIT. Driving the env tick by tick (instead of step(), which
jumps to the next decision point) lets the GUI animate every tick, while rewards, events and the
discounted return stay identical to barista.evaluation.runner.run_episode (see tests/test_game.py).

Score: game points = 100 x the undiscounted, unnormalised reward, i.e.
    +100*R0 per delivered drink, -100*alpha*W^2 for a wait of W ticks (charged tick by tick),
    -100*c_balk per customer turned away, -100*c_waste per expired shot.
"""
from __future__ import annotations

import csv
from pathlib import Path

from barista.env.cafe_env import CafeEnv
from barista.env.recipes import RECIPES
from barista.evaluation.metrics import episode_metrics
from barista.policies.base import make_policy

POINTS = 100.0


class TickSim:
    """One episode of CafeEnv, advanced one tick at a time."""

    def __init__(self, config, seed):
        self.config = config
        self.seed = seed
        self.env = CafeEnv(config)
        self.env.reset(seed)
        self.scale = POINTS * config["reward"]["c_abandon"]  # env rewards are divided by c_abandon
        self.ret = 0.0        # discounted return, same definition as run_episode
        self.points = 0.0     # undiscounted reward in game points
        self.events = []      # every event so far
        self.trace = [0.0]    # trace[t] = points when the env clock shows tick t

    def done(self):
        return self.env.done()

    def arm_busy(self):
        return self.env.t < self.env.arm_free_at

    def at_decision(self):
        """Arm free and something other than WAIT is possible (CafeEnv._decision_point)."""
        return not self.env.done() and len(self.env.valid_actions()) > 1

    def can(self, action):
        return action in self.env.valid_actions()

    def apply(self, action):
        """Start a macro action now. WAIT needs no call: just let the tick pass."""
        if action not in self.env.valid_actions():
            raise ValueError(f"invalid action {action} at t={self.env.t}")
        self.env._apply(action)

    def tick(self):
        """Advance the clock by one tick; returns the events of that tick."""
        env = self.env
        env.events = []
        k = env.t
        r = env._tick()
        self.ret += env.gamma ** k * r
        self.points += r * self.scale
        new = list(env.events)
        self.events.extend(new)
        self.trace.append(self.points)
        return new

    def points_at(self, t):
        return self.trace[min(max(int(t), 0), len(self.trace) - 1)]

    def metrics(self):
        """Same metrics as the evaluation table, plus the game score."""
        return {"points": round(self.points, 1), **episode_metrics(self.events, self.ret, self.config)}


def run_policy(config, seed, name):
    """Play a whole episode with a registered policy; same decisions as run_episode."""
    sim = TickSim(config, seed)
    policy = make_policy(name, config)
    policy.reset()
    while not sim.done():
        action = policy.act(sim.env)
        sim.apply(action)
        sim.tick()
        while not sim.done() and not sim.at_decision():
            sim.tick()
    return sim


def delivering_ids(env):
    return {order.order_id for order, _ in env.delivering}


def is_waiting(env, order):
    """Ordered, but no cup yet."""
    return not order.in_dispenser() and order.order_id not in delivering_ids(env)


def source(order):
    """Station where the cup of this order is picked up (the unit it stands in, or the cup tower)."""
    return order.location if order.in_dispenser() else "CUPS"


def unit_for(env, kind):
    """Unit of this kind the env would use right now: the first free one, else the first one."""
    free = env._free_unit(kind)
    if free is not None:
        return free
    return next(name for name in env.units if env.unit_kind[name] == kind)


def destination(env, order):
    """Station where advance(order) would put the cup right now (mirrors CafeEnv._apply)."""
    recipe = RECIPES[order.drink]
    if not order.in_dispenser():
        shot = (recipe[0] == "COFFEE" and len(env.buffer) > 0
                and (len(recipe) == 1 or env._free_unit(recipe[1]) is not None))
        if shot:  # a buffered shot replaces the coffee step
            return "PICKUP" if len(recipe) == 1 else unit_for(env, recipe[1])
        return unit_for(env, recipe[0])
    nxt = order.next_target()
    return "PICKUP" if nxt == "deliver" else unit_for(env, nxt)


def shot_station(env):
    """Coffee machine where pre_shot would brew right now (None if every machine is taken)."""
    return env._free_unit("COFFEE")


def shots_in_pipeline(env):
    """Shots on the shelf plus the ones brewing; pre_shot is only possible below shot_buffer_max."""
    return len(env.buffer) + sum(d.occupant == "SHOT" for d in env.dispensers)


def uses_shot(env, order):
    """True if starting this order now would use a pre-pulled shot instead of a coffee machine."""
    return (is_waiting(env, order) and len(env.buffer) > 0 and RECIPES[order.drink][0] == "COFFEE"
            and (len(RECIPES[order.drink]) == 1 or env._free_unit(RECIPES[order.drink][1]) is not None))


def rush_hidden(config):
    """True if the rush start is random and hidden from the policies (and from the player)."""
    return config["derived"].get("rush_start_ticks") is not None


def rush_profile(env, ticks):
    """P(rush is on at tick u) under the env's current belief, for every u in `ticks`."""
    b = env.belief
    return [float(b.w[(b.starts <= u) & (u < b.starts + b.length)].sum()) for u in ticks]


def save_results(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path
