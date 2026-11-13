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
from barista.env.recipes import DISPENSER, RECIPES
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
    """Station where the cup of this order is picked up."""
    return order.location if order.in_dispenser() else "CUPS"


def destination(env, order):
    """Station where advance(order) would put the cup right now (mirrors CafeEnv._apply)."""
    recipe = RECIPES[order.drink]
    if not order.in_dispenser():
        shot = (recipe[0] == "COFFEE" and len(env.buffer) > 0
                and (len(recipe) == 1 or env.dispensers[DISPENSER[recipe[1]]].free()))
        if shot:  # a buffered shot replaces the coffee step
            return "PICKUP" if len(recipe) == 1 else recipe[1]
        return recipe[0]
    nxt = order.next_target()
    return "PICKUP" if nxt == "deliver" else nxt


def uses_shot(env, order):
    """True if starting this order now would use a pre-pulled shot instead of the coffee machine."""
    return is_waiting(env, order) and destination(env, order) != RECIPES[order.drink][0]


def save_results(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path
