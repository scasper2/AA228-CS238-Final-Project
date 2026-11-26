"""
CafeEnv: simulator of the single-arm robotic café (semi-MDP with macro actions).

Owns the full TRUE state:
- current tick t (dt = 5 s, episode = T_END ticks)
- pre-generated arrival stream for the episode (see demand.generate_episode)
- order slots (up to N_MAX), re-sorted by arrival after every step: drink, recipe progress,
  arrival tick, current dispenser, ready_at tick, PRIVATE _ptype and _patience (hidden!)
- one DispenserState per dispenser (occupant + busy_until), arm busy-until tick
- buffer of pre-pulled espresso shots with their ages
- per-customer belief P(impatient) (see belief.py)

Public API (agreed, see README "Env API (agreed)"):
    CafeEnv(config: dict)
    reset(seed)                 -> obs   (encoded vector from observation.py)
    step(action)                -> obs, R, done, info
                                   R    = sum_k gamma**k * r_k over the macro (already discounted)
                                   info = {"tau": ticks elapsed, "events": [...]}
                                   raises on invalid actions
    valid_actions()             -> list[int]
    valid_mask()                -> bool array of length n_actions
    orders_view()               -> read-only info per slot: drink, wait, remaining time, belief
    clone()                     -> independent deep copy incl. RNG state (for MCTS)
    reseed(seed)                -> regenerate FUTURE arrivals (MCTS must not know the future)
    resample_hidden_types(rng)  -> redraw _ptype and residual _patience of waiting customers
                                   from their beliefs (residual patience is geometric again)

Events: {"type": "deliver"|"abandon"|"balk"|"waste", "t": int, "order_id": int, "wait": int}

Action space (N_MAX + 2 actions):
    0..N_MAX-1  advance(i): i-th OLDEST open order: start it / move its cup to the next
                dispenser / deliver it
    N_MAX       pre_shot:   pull an espresso shot into the buffer
    N_MAX + 1   wait:       idle for exactly one tick

Notes
- A finished cup still sitting in a dispenser BLOCKS that dispenser ("free" = occupant is None).
- location / dispenser ids are the names from recipes.DISPENSER ("COFFEE", ...).
- Exogenous randomness (arrivals, drinks, types, patience) is pre-generated at reset;
  action-dependent noise uses a SEPARATE generator -> same seed = same customers for every
  policy (common random numbers).
- Slots are always sorted by arrival so action i and observation slot i mean the same thing.
- Policies never read _ptype / _patience.
"""

import copy
import numpy as np

from barista.env.demand import generate_episode
from barista.env.entities import DispenserState, Order, ShotBuffer
from barista.env.recipes import DISPENSER, RECIPES, dispense_durations
from barista.utils.seeding import make_rng
from barista.env.demand import generate_episode, sample_rush
from barista.env.rush_belief import RushBelief


class CafeEnv:
    def __init__(self, config):
        self.config = config
        self.N_MAX = config["cafe"]["n_max_orders"]
        self.B_MAX = config["cafe"]["shot_buffer_max"]
        self.TAU = config["cafe"]["shot_expiry_ticks"]
        self.T_END = config["derived"]["T_END"]
        self.T_LIMIT = 3 * self.T_END
        self.gamma = config["time"]["gamma"]
        self.timings = dispense_durations(config)
        self.dispense, self.MOVE, self.DELIVER = self.timings
        self.PRE_SHOT = self.N_MAX
        self.WAIT = self.N_MAX + 1
        self.n_actions = self.N_MAX + 2
        n = config["cafe"]["n_coffee_machines"]
        self.units = list(DISPENSER) + [f"COFFEE{i}" for i in range(2, n + 1)]
        self.unit_idx = {name: position for position, name in enumerate(self.units)}
        self.unit_kind = {
            name: "".join(c for c in name if c.isupper()) for name in self.units
        }

    def reset(self, seed):
        rng = make_rng(seed)
        self._rush = sample_rush(rng, self.config)
        stream = generate_episode(rng, self.config, rush=self._rush)
        self.arrivals = {arr.tick: arr for arr in stream}
        self.t = 0
        self.orders = []
        self.dispensers = [DispenserState() for _ in self.units]
        self.arm_free_at = 0
        self.buffer = ShotBuffer()
        self.next_id = 0
        self.delivering = []
        self.events = []
        self.belief = RushBelief(self.config)
        self.belief.update(0, 0 in self.arrivals)
        self._arrive()
        return self._obs()

    def done(self):
        return (self.t >= self.T_END and not self.orders) or self.t >= self.T_LIMIT

    def step(self, action):
        if action not in self.valid_actions():
            raise ValueError(f"invalid action {action} at t={self.t}")
        self.events = []
        self._apply(action)
        R, k = 0.0, 0
        if action == self.WAIT:
            R += self._tick()
            k = 1
        while not self.done() and not self._decision_point():
            R += self.gamma**k * self._tick()
            k += 1
        return self._obs(), R, self.done(), {"tau": k, "events": self.events}

    def _apply(self, action):
        t = self.t
        if action == self.WAIT:
            return
        if action == self.PRE_SHOT:
            coffee = self.dispensers[self.unit_idx[self._free_unit("COFFEE")]]
            coffee.occupant = "SHOT"
            coffee.busy_until = (
                t + self.MOVE + self.dispense[DISPENSER["COFFEE"]] + self.MOVE
            )
            self.arm_free_at = t + self.MOVE
            return

        order = self.orders[action]
        recipe = RECIPES[order.drink]

        if not order.in_dispenser():
            if (
                recipe[0] == "COFFEE"
                and len(self.buffer) > 0
                and self._shot_usable(order)
            ):
                self.buffer.pop_oldest()
                if len(recipe) == 1:
                    self._start_delivery(order, t + self.MOVE + self.DELIVER)
                else:
                    self._place(order, step=1)
            else:
                self._place(order, step=0)
            return

        if order.next_target() == "deliver":
            self.dispensers[self.unit_idx[order.location]] = DispenserState()
            self._start_delivery(order, t + self.DELIVER)
            return

        self._place(order, step=order.step + 1)

    def _place(self, order, step):
        if order.in_dispenser():
            self.dispensers[self.unit_idx[order.location]] = DispenserState()
        kind = RECIPES[order.drink][step]
        unit = self._free_unit(kind)
        m = self.unit_idx[unit]
        ready = self.t + self.MOVE + self.dispense[DISPENSER[kind]]
        self.dispensers[m] = DispenserState(busy_until=ready, occupant=order.order_id)
        order.step, order.location, order.ready_at = step, unit, ready
        self.arm_free_at = self.t + self.MOVE

    def _start_delivery(self, order, done_at):
        order.location = None
        self.arm_free_at = done_at
        self.delivering.append((order, done_at))

    def _shot_usable(self, order):
        recipe = RECIPES[order.drink]
        return len(recipe) == 1 or self._free_unit(recipe[1]) is not None

    def _tick(self):
        rw = self.config["reward"]
        r = -sum(rw["alpha"] * (2 * o.wait(self.t) + 1) for o in self.orders)
        self.t += 1
        self.belief.update(self.t, self.t in self.arrivals)

        for order, done_at in list(self.delivering):
            if self.t >= done_at:
                self.delivering.remove((order, done_at))
                self.orders.remove(order)
                self.events.append(
                    {
                        "type": "deliver",
                        "t": self.t,
                        "order_id": order.order_id,
                        "wait": order.wait(self.t),
                    }
                )
                r += rw["R0"]

        for m, d in enumerate(self.dispensers):
            if d.occupant == "SHOT" and self.t >= d.busy_until:
                self.buffer.add(self.t)
                self.dispensers[m] = DispenserState()
        expired = self.buffer.expire(self.t, self.TAU)
        for _ in range(expired):
            self.events.append(
                {"type": "waste", "t": self.t, "order_id": -1, "wait": 0}
            )
        r -= rw["c_waste"] * expired

        r += self._arrive()
        return r / rw["c_abandon"]

    def _arrive(self):
        arr = self.arrivals.get(self.t)
        if arr is None or self.t >= self.T_END:
            return 0.0
        if len(self.orders) >= self.N_MAX:
            self.events.append({"type": "balk", "t": self.t, "order_id": -1, "wait": 0})
            return -self.config["reward"]["c_balk"]
        self.orders.append(
            Order(
                order_id=self.next_id,
                drink=arr.drink,
                arrival=self.t,
                belief=0.0,
                _ptype=None,
                _patience=None,
            )
        )
        self.next_id += 1
        return 0.0

    def _advance_ok(self, i):
        if i >= len(self.orders):
            return False
        order = self.orders[i]
        recipe = RECIPES[order.drink]
        if not order.in_dispenser():
            shot = (
                recipe[0] == "COFFEE"
                and len(self.buffer) > 0
                and self._shot_usable(order)
            )
            return shot or self._free_unit(recipe[0]) is not None
        if not order.step_done(self.t):
            return False
        nxt = order.next_target()
        return nxt == "deliver" or self._free_unit(nxt) is not None

    def valid_actions(self):
        if self.t < self.arm_free_at:
            return [self.WAIT]
        acts = [i for i in range(self.N_MAX) if self._advance_ok(i)]
        brewing = sum(d.occupant == "SHOT" for d in self.dispensers)
        if (
            self._free_unit("COFFEE") is not None
            and len(self.buffer) + brewing < self.B_MAX
        ):
            acts.append(self.PRE_SHOT)
        acts.append(self.WAIT)
        return acts

    def valid_mask(self):
        mask = np.zeros(self.n_actions, dtype=bool)
        mask[self.valid_actions()] = True
        return mask

    def _decision_point(self):
        return self.t >= self.arm_free_at and len(self.valid_actions()) > 1

    def orders_view(self):
        return [
            {
                "slot": i,
                "order_id": o.order_id,
                "drink": o.drink,
                "wait": o.wait(self.t),
                "remaining": o.remaining_time(self.t, self.timings),
                "next": o.next_target(),
                "in_dispenser": o.in_dispenser(),
                "ready": o.step_done(self.t),
            }
            for i, o in enumerate(self.orders)
        ]

    def _obs(self):
        return None

    def clone(self):
        return copy.deepcopy(self)

    def reseed(self, seed, rush=None):
        rng = make_rng(seed)
        if rush is None:
            rush = self.belief.sample(rng)
        self._rush = rush
        future = generate_episode(rng, self.config, t_start=self.t + 1, rush=rush)
        self.arrivals = {arr.tick: arr for arr in future}

    def _free_unit(self, kind):
        for name in self.units:
            if (
                self.unit_kind[name] == kind
                and self.dispensers[self.unit_idx[name]].free()
            ):
                return name
        return None
