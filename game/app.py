"""
Robo Barista: pygame front end. Start it with `python scripts/play.py` (see game/README.md).

The player walks along the machines and carries cups by hand. Picking a cup up is only a
game-layer state; the simulator changes when the cup is put down at its destination, which is
exactly one macro action of CafeEnv (advance(i)). Pre-pulling a shot is pre_shot, and every
tick without an action is a WAIT. See game/sim.py for how ticks and scores map to the env.

Modes
    fair    the clock stops whenever the env is at a decision point and continues when the player
            acts or holds SPACE (= WAIT). Walking costs no simulation time, so the player solves
            the same semi-MDP as the policies, with the same customers and the same reward.
    arcade  the clock never stops (walking and thinking cost ticks). For fun; not a 1:1 comparison.
    watch   a policy plays and the player only watches.

Variants of the café (both come from the config, the game adds no rules)
    several coffee machines   every unit of the env ("COFFEE", "COFFEE2", ...) is a station. The env
                              decides which machine a cup or a shot goes to (the first free one); the
                              game shows that machine as the destination.
    hidden rush               the rush window is not shown. The day bar and the "RUSH?" gauge show the
                              env's belief (env.belief), which is all a policy may use as well. The true
                              window is revealed when the shift is over.
"""
from __future__ import annotations

import argparse
import math
import os
from datetime import datetime

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame  # noqa: E402

from barista.env.cafe_env import CafeEnv  # noqa: E402
from barista.env.recipes import RECIPES  # noqa: E402
from barista.policies.base import make_policy  # noqa: E402
from barista.utils.config import load_config  # noqa: E402
from barista.utils.seeding import eval_seeds  # noqa: E402

from game import REPO, layout as L, sim as gs  # noqa: E402
from game.art import INGREDIENT, PAL, Art, shade  # noqa: E402
from game.pixelfont import PixelFont  # noqa: E402

DEFAULT_OPPONENTS = ["fifo", "gcmu", "random"]
SPEEDS = {  # seconds of real time per tick, five levels each
    "fair": [0.45, 0.32, 0.24, 0.16, 0.10],
    "arcade": [0.90, 0.70, 0.55, 0.42, 0.32],
    "watch": [0.45, 0.32, 0.24, 0.16, 0.08],
}
WALK_SPEED = 280.0                 # internal pixels per second
URGENCY_MIN = (1.5, 3.0, 4.5)      # wait in minutes at which a customer turns yellow / orange / red
URGENCY_COLORS = [PAL["green"], PAL["yellow"], PAL["orange"], PAL["red"]]
CONTROLS = [
    ("A/D  ARROWS", "WALK"),
    ("E", "TAKE A CUP / PUT IT DOWN"),
    ("W/S  1-6", "CHOOSE THE ORDER FOR A NEW CUP"),
    ("F", "PRE-PULL A SHOT AT A COFFEE MACHINE"),
    ("SPACE", "LET TIME PASS (FAIR MODE)"),
    ("Q", "PUT THE CUP BACK"),
    ("P   +/-   H", "PAUSE   SPEED   HELP"),
]


def pick_scale():
    """Largest integer zoom that fits the desktop comfortably."""
    try:
        dw, dh = pygame.display.get_desktop_sizes()[0]
    except Exception:
        return 3
    return int(max(2, min(5, min(dw * 0.92 // L.W, dh * 0.85 // L.H))))


class Game:
    def __init__(self, config, seed=None, mode="fair", opponents=None, watch=None,
                 scale=None, headless=False, save=True):
        self.config = config
        self.watch = watch
        self.mode = "watch" if watch else mode
        names = DEFAULT_OPPONENTS if opponents is None else list(opponents)
        self.opponent_names = [n for n in names if n != watch]
        self.seed = eval_seeds(config)[0] if seed is None else seed
        self.save = save
        self.headless = headless

        self.tpm = config["derived"]["ticks_per_min"]
        self.dt_s = config["time"]["dt_seconds"]
        rw = config["reward"]
        self.p_deliver = gs.POINTS * rw["R0"]
        self.p_balk = gs.POINTS * rw["c_balk"]
        self.p_waste = gs.POINTS * rw["c_waste"]
        self.p_alpha = gs.POINTS * rw["alpha"]

        pygame.display.init()
        self.font = PixelFont()
        self.art = Art()
        self.window = None
        if not headless:
            pygame.display.set_caption("Robo Barista")
            pygame.display.set_icon(self.art.icon())
            zoom = scale or pick_scale()
            self.window = pygame.display.set_mode((L.W * zoom, L.H * zoom))
        self.low = pygame.Surface((L.W, L.H))
        layout_env = CafeEnv(config)               # only for the unit names; never reset or stepped
        self.unit_kind = dict(layout_env.unit_kind)
        self.stations, self.shelf_x = L.station_layout(layout_env.units, layout_env.unit_kind, self.font.width)
        self.station_x = dict(self.stations)
        self.hidden = gs.rush_hidden(config)
        self.bg = self.art.background(self.stations, self.shelf_x)
        self.dim = pygame.Surface((L.W, L.H), pygame.SRCALPHA)
        self.dim.fill((16, 14, 28, 185))

        self.held = {"left": False, "right": False, "wait": False}
        self.speed_idx = 2
        self.clock_t = 0.0
        self.running = True
        self.screen = "title"
        self.title_choice = 1 if mode == "arcade" else 0
        self.sim = None
        self.ghosts = {}
        self.results = None
        self.saved_path = None
        self.paused = False
        self.show_help = False
        self._profile = (None, [])  # cache for the belief shown in the day bar (hidden rush)
        self.attempts = {}         # seed -> how often this customer stream was started in this session

    # ------------------------------------------------------------------ match setup
    @property
    def tick_len(self):
        return SPEEDS[self.mode][self.speed_idx]

    @property
    def player_name(self):
        return self.watch.upper() if self.watch else "YOU"

    def start(self, seed=None, mode=None):
        """Begin a shift: run the rival policies on the same customers, then hand over to the player."""
        if seed is not None:
            self.seed = seed
        if mode is not None and not self.watch:
            self.mode = mode
        self.attempts[self.seed] = self.attempts.get(self.seed, 0) + 1
        self._splash("PREPARING THE RIVALS...")
        self.ghosts = {}
        for name in self.opponent_names:
            try:
                self.ghosts[name] = gs.run_policy(self.config, self.seed, name)
            except Exception as exc:  # e.g. a policy that is registered but not implemented yet
                print(f"[game] skipping rival {name!r}: {type(exc).__name__}: {exc}")
        self.sim = gs.TickSim(self.config, self.seed)
        self.autopilot = None
        if self.watch:
            self.autopilot = make_policy(self.watch, self.config)
            self.autopilot.reset()
        self.first_decision = True
        self.px = float(self.station_x["CUPS"])
        self.facing = 1
        self.walk_t = 0.0
        self.auto_x = self.px
        self.auto_speed = WALK_SPEED
        self.carry = None          # order id of the cup in the barista's hands
        self.carry_src = None      # station it was taken from
        self.place_intent = 0.0    # seconds for which a "put down" pressed while the arm was busy is retried
        self.sel = None            # order chosen for the next new cup (None = oldest waiting order)
        self.rail = [None] * self.sim.env.N_MAX
        self.cust = {}
        self.leaving = []
        self.floaters = []
        self.acc = 0.0
        self.wait_pending = 0
        self.wait_block = False    # holding SPACE stops when something new comes up, until it is pressed again
        self.paused = False
        self.show_help = False
        self.msg, self.msg_t = "", 0.0
        self.results = None
        self.saved_path = None
        self.screen = "play"
        self.busy_since = {}       # dispenser -> ((occupant, busy_until), tick it started): for the progress bars
        self._sync_orders()

    # ------------------------------------------------------------------ small helpers
    def _track_dispensers(self):
        """Remember when each dispenser started its current job, so progress bars need no timing assumptions."""
        env = self.sim.env
        for m, d in enumerate(env.dispensers):
            job = (d.occupant, d.busy_until)
            if d.occupant is None:
                self.busy_since.pop(m, None)
            elif self.busy_since.get(m, (None, 0))[0] != job:
                self.busy_since[m] = (job, env.t)

    def order(self, oid):
        for o in self.sim.env.orders:
            if o.order_id == oid:
                return o
        return None

    def rail_no(self, oid):
        return self.rail.index(oid) + 1 if oid in self.rail else 0

    def label(self, o):
        return f"#{self.rail_no(o.order_id)} {o.drink.upper()}"

    def urgency(self, wait):
        return sum(wait / self.tpm >= m for m in URGENCY_MIN)

    def mmss(self, ticks):
        secs = int(round(ticks * self.dt_s))
        return f"{secs // 60}:{secs % 60:02d}"

    def say(self, text):
        self.msg, self.msg_t = text, 1.6

    def station(self):
        name, x = min(self.stations, key=lambda st: abs(st[1] - self.px))
        return name if abs(x - self.px) <= L.REACH else None

    def goto(self, name):
        self.px = float(self.station_x[name])

    def frac(self):
        """Progress within the current tick, for smooth bars."""
        return min(self.acc / self.tick_len, 1.0) if self.screen == "play" else 0.0

    def waiting_orders(self):
        env = self.sim.env
        return [o for o in env.orders if gs.is_waiting(env, o)]

    def selected(self):
        """Order that gets the next new cup."""
        waiting = self.waiting_orders()
        for o in waiting:
            if o.order_id == self.sel:
                return o
        return waiting[0] if waiting else None

    def cup_content(self, o, step_finished):
        """Colour of what is in the cup of order o."""
        if o is None or not o.in_dispenser():
            return None
        done = o.step + (1 if step_finished else 0)
        return INGREDIENT[RECIPES[o.drink][done - 1]] if done > 0 else None

    # ------------------------------------------------------------------ player actions
    def select(self, oid):
        self.sel = oid

    def cycle(self, direction):
        waiting = self.waiting_orders()
        if waiting:
            i = waiting.index(self.selected())
            self.sel = waiting[(i + direction) % len(waiting)].order_id

    def pick_number(self, k):
        oid = self.rail[k] if 0 <= k < len(self.rail) else None
        o = self.order(oid) if oid is not None else None
        if o is None or not gs.is_waiting(self.sim.env, o):
            self.say(f"TICKET {k + 1}: NOTHING TO START")
            return
        self.sel = oid
        if self.carry is None and self.station() == "CUPS":
            self.carry, self.carry_src = oid, "CUPS"

    def cancel(self):
        if self.carry is not None:
            self.carry = None
            self.say("PUT BACK")

    def wait_tick(self):
        """Fair mode: let one tick pass (WAIT)."""
        self.wait_block = False
        self.wait_pending = max(self.wait_pending, 1)

    def _options(self):
        """Orders that can be advanced right now, and all open orders (to notice news while waiting)."""
        env = self.sim.env
        return ({env.orders[a].order_id for a in env.valid_actions() if a < env.N_MAX},
                {o.order_id for o in env.orders})

    def interact(self):
        if self.screen != "play" or self.autopilot is not None:
            return
        st = self.station()
        if st is None:
            self.say("NOTHING HERE")
        elif self.carry is None:
            self._pick(st)
        else:
            self._place(st)

    def _pick(self, st):
        env = self.sim.env
        if st == "CUPS":
            o = self.selected()
            if o is None:
                self.say("NO WAITING ORDERS")
            else:
                self.carry, self.carry_src = o.order_id, "CUPS"
        elif st == "PICKUP":
            self.say("BRING A FINISHED DRINK HERE")
        else:
            occ = env.dispensers[env.unit_idx[st]].occupant
            if occ is None:
                self.say("PRESS F TO PRE-PULL A SHOT" if self.unit_kind[st] == "COFFEE" else "NO CUP HERE")
            elif occ == "SHOT":
                self.say("A SHOT IS BREWING")
            elif self.order(occ).step_done(env.t):
                self.carry, self.carry_src = occ, st
            else:
                self.say("NOT READY YET")

    def _place(self, st):
        env = self.sim.env
        o = self.order(self.carry)
        if o is None:
            self.carry = None
            return
        dest = gs.destination(env, o)
        if st == dest:
            slot = env.orders.index(o)
            if self.sim.can(slot):
                self._apply(slot)
            elif self.sim.arm_busy():
                self.place_intent = 0.6
            else:
                self.say(f"{dest} IS OCCUPIED")
        elif st == self.carry_src:
            self.cancel()
        else:
            self.say(f"TAKE IT TO {dest}")

    def pull_shot(self):
        if self.screen != "play" or self.autopilot is not None:
            return
        env = self.sim.env
        if self.carry is not None:
            self.say("HANDS FULL")
        elif self.unit_kind.get(self.station()) != "COFFEE":
            self.say("GO TO A COFFEE MACHINE")
        elif self.sim.arm_busy():
            self.say("ARM BUSY")
        elif gs.shots_in_pipeline(env) >= env.B_MAX:
            self.say("THE SHOT SHELF IS FULL" if len(env.buffer) >= env.B_MAX else "NO ROOM ON THE SHELF FOR ANOTHER SHOT")
        elif gs.shot_station(env) is None:
            one = list(self.unit_kind.values()).count("COFFEE") == 1
            self.say("THE COFFEE MACHINE IS BUSY" if one else "ALL COFFEE MACHINES ARE BUSY")
        elif self.station() != gs.shot_station(env):   # the env always brews in the first free machine
            self.say(f"THIS ONE IS BUSY, USE {gs.shot_station(env)}")
        elif self.sim.can(env.PRE_SHOT):
            self._apply(env.PRE_SHOT)

    def _apply(self, action):
        """The only place where the player changes the simulation."""
        env = self.sim.env
        shots = len(env.buffer)
        self.sim.apply(action)
        self._track_dispensers()
        if len(env.buffer) < shots:
            self._float("SHOT USED", self.shelf_x, L.SHELF_Y - 14, PAL["cyan"])
        if action != env.PRE_SHOT and self.autopilot is None:
            self.carry = None
        self.place_intent = 0.0
        self.wait_pending = 0

    # ------------------------------------------------------------------ clock
    def time_flows(self):
        if self.screen != "play" or self.paused or self.show_help:
            return False
        if self.mode != "fair":
            return True
        return not self.sim.at_decision() or self.wait_pending > 0

    def update(self, dt):
        self.clock_t += dt
        if self.screen != "play":
            if self.screen == "results":
                self._animate(dt)
            return
        if self.paused or self.show_help:
            return
        self._move_player(dt)
        if self.place_intent > 0:
            self.place_intent -= dt
            o = self.order(self.carry) if self.carry is not None else None
            if o is not None and self.station() == gs.destination(self.sim.env, o):
                slot = self.sim.env.orders.index(o)
                if self.sim.can(slot):
                    self._apply(slot)
        if not self.held["wait"]:
            self.wait_block = False
        if self.mode == "fair" and self.held["wait"] and not self.wait_block and self.sim.at_decision():
            self.wait_pending = max(self.wait_pending, 1)
        if self.time_flows():
            self.acc += dt
            while self.acc >= self.tick_len:
                self.acc -= self.tick_len
                self._tick()
                if self.screen != "play":
                    break
                if not self.time_flows():   # fair mode: freeze exactly on a tick boundary
                    self.acc = 0.0
                    break
        self._animate(dt)

    def _tick(self):
        env = self.sim.env
        was_decision = self.sim.at_decision()
        if self.autopilot is not None and (self.first_decision or was_decision):
            action = self.autopilot.act(env)
            if action != env.WAIT:
                self._auto_apply(action)
        self.first_decision = False
        ready, present = self._options()
        events = self.sim.tick()
        self._track_dispensers()
        if was_decision and self.wait_pending > 0:
            self.wait_pending -= 1
        now_ready, now_present = self._options()
        if (now_ready - ready) or (now_present - present):   # a cup got ready or a customer arrived
            self.wait_block = True
        self._on_events(events)
        self._sync_orders()
        if self.sim.done():
            self.finish()

    def _auto_apply(self, action):
        """Watch mode: apply the policy's action and send the barista to where it happens."""
        env = self.sim.env
        if action == env.PRE_SHOT:
            target = gs.shot_station(env)
        else:
            o = env.orders[action]
            target = gs.destination(env, o)
            self.carry = o.order_id
        self._apply(action)
        self.auto_x = float(self.station_x[target])
        self.auto_speed = max(WALK_SPEED, abs(self.auto_x - self.px) / (0.8 * self.tick_len))

    def _sync_orders(self):
        env = self.sim.env
        ids = [o.order_id for o in env.orders]
        for k, oid in enumerate(self.rail):
            if oid is not None and oid not in ids:
                self.rail[k] = None
        for slot, o in enumerate(env.orders):
            if o.order_id not in self.rail:
                self.rail[self.rail.index(None)] = o.order_id
            if o.order_id not in self.cust:
                look = (o.order_id * 5 + self.seed) % len(self.art.customers)
                self.cust[o.order_id] = {"x": -8.0, "tx": 0.0, "look": look}
            self.cust[o.order_id]["tx"] = float(L.QUEUE_X0 - slot * L.QUEUE_DX)
        for oid in [oid for oid in self.cust if oid not in ids]:
            del self.cust[oid]
        if self.carry is not None and self.carry not in ids:
            self.carry = None
        if self.sel is not None and self.sel not in [o.order_id for o in self.waiting_orders()]:
            self.sel = None

    def _on_events(self, events):
        for e in events:
            if e["type"] == "deliver":
                c = self.cust.pop(e["order_id"], None)
                x = c["x"] if c else float(L.QUEUE_X0)
                net = self.p_deliver - self.p_alpha * e["wait"] ** 2
                self._float(f"{net:+.0f}", x, L.BUBBLE_Y, PAL["green"] if net >= 0 else PAL["red"])
                self.leaving.append({"x": x, "vx": 80.0, "look": c["look"] if c else 0,
                                     "age": 0.0, "life": 1.3, "kind": "happy"})
            elif e["type"] == "balk":
                self._float(f"-{self.p_balk:.0f} LOST", 46, L.BUBBLE_Y + 2, PAL["red"])
                self.leaving.append({"x": -8.0, "vx": 90.0, "look": e["t"] % len(self.art.customers),
                                     "age": 0.0, "life": 1.1, "kind": "balk"})
            elif e["type"] == "waste":
                self._float(f"-{self.p_waste:.0f}", self.shelf_x, L.SHELF_Y - 14, PAL["red"])

    def _float(self, text, x, y, color):
        self.floaters.append({"text": text, "x": x, "y": y, "color": color, "age": 0.0})

    def _move_player(self, dt):
        if self.autopilot is not None:
            dx = self.auto_x - self.px
            step = self.auto_speed * dt
            if abs(dx) <= step:      # arrived: the cup is where the env already has it
                self.px = self.auto_x
                self.walk_t = 0.0
                self.carry = None
            else:
                self.px += math.copysign(step, dx)
                self.facing = 1 if dx > 0 else -1
                self.walk_t += dt
            return
        direction = int(self.held["right"]) - int(self.held["left"])
        if direction:
            self.px = min(L.W - 16.0, max(16.0, self.px + direction * WALK_SPEED * dt))
            self.facing = direction
            self.walk_t += dt
        else:
            self.walk_t = 0.0

    def _animate(self, dt):
        self.msg_t = max(0.0, self.msg_t - dt)
        for c in self.cust.values():
            dx = c["tx"] - c["x"]
            step = 120.0 * dt
            c["x"] = c["tx"] if abs(dx) <= step else c["x"] + math.copysign(step, dx)
        for p in self.leaving:
            back = p["kind"] == "balk" and p["age"] > 0.5
            p["x"] += (-p["vx"] if back else p["vx"]) * dt
            p["age"] += dt
        self.leaving = [p for p in self.leaving if p["age"] < p["life"]]
        for f in self.floaters:
            f["age"] += dt
        self.floaters = [f for f in self.floaters if f["age"] < 1.4]

    # ------------------------------------------------------------------ end of shift
    def _row(self, name, sim, kind):
        return {"player": name, "kind": kind, "mode": self.mode, "seed": self.seed,
                "attempt": self.attempts.get(self.seed, 1) if kind == "human" else 1,
                "episode_minutes": self.config["time"]["episode_minutes"],
                "rush_rate_per_min": self.config["demand"]["rush_rate_per_min"],
                "coffee_machines": self.config["cafe"]["n_coffee_machines"], "rush_hidden": self.hidden,
                "lost": sum(e["type"] == "balk" for e in sim.events), **sim.metrics()}

    def finish(self):
        rows = [self._row(self.player_name, self.sim, "policy" if self.watch else "human")]
        rows += [self._row(name.upper(), ghost, "policy") for name, ghost in self.ghosts.items()]
        rows.sort(key=lambda r: -r["points"])
        self.results = rows
        if self.save and not self.watch:
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            path = REPO / "results" / "human" / f"{stamp}_seed{self.seed}_{self.mode}.csv"
            try:
                self.saved_path = gs.save_results(path, rows)
            except OSError as exc:
                print(f"[game] could not save results: {exc}")
        self.screen = "results"

    # ------------------------------------------------------------------ drawing
    def draw(self):
        s = self.low
        s.blit(self.bg, (0, 0))
        if self.sim is None or self.screen == "title":
            self._draw_signs(None)
            self._draw_title()
            return
        self._draw_stations()
        self._draw_customers()
        self._draw_player()
        self._draw_floaters()
        self._draw_top()
        self._draw_rank()
        for k in range(len(self.rail)):
            self._draw_ticket(k)
        self._draw_hint()
        if self.screen == "results":
            self._draw_results()
        elif self.show_help:
            self._draw_help()
        elif self.paused:
            self._draw_pause()

    def _bar(self, x, y, w, h, frac, color, back=PAL["ink"]):
        self.low.fill(back, (x, y, w, h))
        fill = int(round(w * max(0.0, min(1.0, frac))))
        if fill > 0:
            self.low.fill(color, (x, y, fill, h))

    @staticmethod
    def _mix(a, b, f):
        f = max(0.0, min(1.0, f))
        return tuple(int(round(x + (y - x) * f)) for x, y in zip(a, b))

    def _panel(self, x, y, w, h):
        self.low.fill(PAL["edge_dark"], (x - 1, y - 1, w + 2, h + 2))
        self.low.fill(PAL["edge"], (x, y, w, h))
        self.low.fill(PAL["panel"], (x + 1, y + 1, w - 2, h - 2))

    def _draw_signs(self, near, dest=None, dest_color=None):
        s = self.low
        for name, x in self.stations + [("SHOTS", self.shelf_x)]:
            w = self.font.width(name)
            s.fill(PAL["ink"], (x - w // 2 - 3, L.SIGN_Y - 2, w + 6, 11))
            if name == dest:       # where the carried cup has to go
                s.fill(dest_color, (x - w // 2 - 2, L.SIGN_Y - 1, w + 4, 9))
                self.font.draw(s, name, (x, L.SIGN_Y), PAL["ink"], align="center")
                continue
            s.fill((38, 36, 58), (x - w // 2 - 2, L.SIGN_Y - 1, w + 4, 9))
            self.font.draw(s, name, (x, L.SIGN_Y), PAL["yellow"] if name == near else PAL["white"], align="center")

    def _draw_stations(self):
        s, env = self.low, self.sim.env
        tf = env.t + self.frac()
        near = None if self.autopilot is not None else self.station()
        blink = int(self.clock_t * 4) % 2 == 0
        dest, dest_color = None, None
        if self.carry is not None and self.autopilot is None and self.order(self.carry) is not None:
            o = self.order(self.carry)
            dest = gs.destination(env, o)
            reachable = self.sim.can(env.orders.index(o)) or self.sim.arm_busy()
            dest_color = PAL["yellow"] if reachable else PAL["red"]
        self._draw_signs(near, dest, dest_color)
        if dest is not None:
            self.font.draw(s, "▼", (self.station_x[dest], L.ARROW_Y + int(self.clock_t * 5) % 2), dest_color,
                           align="center", shadow=PAL["ink"])
        if near is not None:
            pygame.draw.rect(s, PAL["yellow"], (self.station_x[near] - 16, L.MACH_Y - 1, 32, 28), 1)

        for name, m in env.unit_idx.items():
            x = self.station_x[name]
            d = env.dispensers[m]
            if d.occupant is None:
                continue
            total = max(1, d.busy_until - self.busy_since.get(m, (None, env.t))[1])
            left = d.busy_until - tf
            if d.occupant == "SHOT":
                s.blit(self.art.shot, (x - 3, L.MACH_Y + 16))
            elif d.occupant != self.carry:
                s.blit(self.art.cup(self.cup_content(self.order(d.occupant), left <= 0)), (x - 3, L.MACH_Y + 15))
            if left > 0:
                self._bar(x - 11, L.MACH_Y + 5, 22, 3, 1 - left / total, PAL["green"])
            elif d.occupant != self.carry and blink:
                self.font.draw(s, "✓", (x, L.MACH_Y + 3), PAL["green"], align="center", shadow=PAL["ink"])

        for i, created in enumerate(env.buffer.created):   # pre-pulled shots and their shelf life
            gx = self.shelf_x - 9 + i * 11
            s.blit(self.art.shot, (gx, L.SHELF_Y - 6))
            life = 1 - (tf - created) / env.TAU
            self._bar(gx, L.SHELF_Y + 4, 5, 2, life, PAL["green"] if life > 0.35 else PAL["red"])

        for o, _ in env.delivering:                         # drink handed over the counter
            s.blit(self.art.cup(INGREDIENT[RECIPES[o.drink][-1]]), (self.station_x["PICKUP"] - 3, L.COUNTER_Y - 5))

    def _draw_person(self, x, look, cup=False, mark=None):
        s = self.low
        y = L.CUST_SPRITE_Y
        pygame.draw.ellipse(s, shade(PAL["tile_b"], 0.82), (x - 6, y + 15, 12, 4))
        s.blit(self.art.customers[look], (x - 6, y))
        if cup:
            s.blit(self.art.cup(PAL["crema"]), (x + 4, y + 7))
        if mark is not None:
            self.font.draw(s, mark[0], (x, y - 9), mark[1], align="center", shadow=PAL["ink"])

    def _draw_customers(self):
        s, env = self.low, self.sim.env
        for o in env.orders:
            c = self.cust.get(o.order_id)
            if c is None:
                continue
            u = self.urgency(o.wait(env.t))
            x = int(c["x"]) + (1 if u == 3 and int(self.clock_t * 10) % 2 else 0)
            self._draw_person(x, c["look"])
            s.fill(URGENCY_COLORS[u], (x - 11, L.BUBBLE_Y, 22, 12))
            s.fill(PAL["white"], (x - 10, L.BUBBLE_Y + 1, 20, 10))
            s.fill(URGENCY_COLORS[u], (x - 1, L.BUBBLE_Y + 12, 2, 1))
            self.font.draw(s, str(self.rail_no(o.order_id)), (x - 8, L.BUBBLE_Y + 3), PAL["ink"])
            s.blit(self.art.drink_icon[o.drink], (x, L.BUBBLE_Y + 2))
        for p in self.leaving:
            if p["kind"] == "happy":
                self._draw_person(int(p["x"]), p["look"], cup=True, mark=("♥", PAL["red"]))
            else:
                self._draw_person(int(p["x"]), p["look"], mark=("!", PAL["red"]))

    def _draw_player(self):
        s = self.low
        frame = 0 if self.walk_t <= 0 else 1 + int(self.walk_t * 9) % 2
        bob = 1 if frame == 1 else 0
        x, y = int(self.px), L.PLAYER_Y
        pygame.draw.ellipse(s, shade(PAL["floor_b"], 0.8), (x - 6, y - 2, 12, 4))
        s.blit((self.art.robot if self.facing > 0 else self.art.robot_flip)[frame], (x - 7, y - 20 - bob))
        if self.carry is not None:
            o = self.order(self.carry)
            if o is not None and o.order_id in gs.delivering_ids(self.sim.env):
                content = INGREDIENT[RECIPES[o.drink][-1]]
            elif o is not None and self.autopilot is None and gs.uses_shot(self.sim.env, o):
                content = INGREDIENT["COFFEE"]          # a pre-pulled shot goes into this cup
            else:   # the human carries a finished step; in watch mode the env has already moved the cup on
                content = self.cup_content(o, self.autopilot is None)
            s.blit(self.art.cup(content), (x + (5 if self.facing > 0 else -11), y - 11 - bob))
        if self.sim.arm_busy() and self.screen == "play":
            self.font.draw(s, "⌛", (x, y - 30), PAL["white"], align="center", shadow=PAL["ink"])

    def _draw_floaters(self):
        for f in self.floaters:
            self.font.draw(self.low, f["text"], (int(f["x"]), int(f["y"] - 12 * f["age"])), f["color"],
                           align="center", shadow=PAL["ink"])

    def _draw_top(self):
        s, env = self.low, self.sim.env
        s.fill(PAL["panel"], (0, 0, L.W, L.TOP_H))
        s.fill(PAL["edge"], (0, L.TOP_H - 1, L.W, 1))
        t, T = env.t, env.T_END
        known = not self.hidden or self.screen == "results"    # a hidden rush is revealed after the shift
        r0, r1 = (int(round(v)) for v in env._rush) if known else (None, None)
        p_now = env.belief.p_rush_now(min(t, T - 1)) if not known else 0.0

        secs = 8 * 3600 + int(t * self.dt_s)
        if t >= T:
            phase, pcol = "CLOSED", PAL["red"]
        elif not known:
            phase, pcol = f"RUSH? {100 * p_now:.0f}%", self._mix(PAL["white"], PAL["orange"], p_now)
        elif r0 <= t < r1:
            phase, pcol = "RUSH HOUR!", PAL["orange"]
        else:
            phase, pcol = ("MORNING" if t < r0 else "AFTERNOON"), PAL["white"]
        w = self.font.draw(s, f"{secs // 3600 % 24:02d}:{secs % 3600 // 60:02d}", (4, 4), PAL["white"])
        self.font.draw(s, phase, (4 + w + 6, 4), pcol)

        bx, by, bw, bh = 4, 16, 122, 8                     # the day, with the rush window marked
        s.fill(PAL["ink"], (bx, by, bw, bh))
        s.fill(PAL["panel2"], (bx + 1, by + 1, bw - 2, bh - 2))
        pos = lambda tick: bx + 1 + int((bw - 2) * min(tick, T) / T)   # noqa: E731
        now = pos(t + self.frac())
        if known:
            s.fill(shade(PAL["orange"], 0.5), (pos(r0), by + 1, pos(r1) - pos(r0), bh - 2))
            s.fill(PAL["dim"], (bx + 1, by + 1, now - bx - 1, bh - 2))
            if now > pos(r0):
                s.fill(PAL["orange"], (pos(r0), by + 1, min(now, pos(r1)) - pos(r0), bh - 2))
        else:   # one column per pixel: how likely the rush is on at that time, given what was seen so far
            cols = range(bx + 1, bx + bw - 1)
            if self._profile[0] != (id(env), t):           # the belief only changes with the tick
                self._profile = ((id(env), t), gs.rush_profile(env, [(c - bx - 1 + 0.5) * T / (bw - 2) for c in cols]))
            profile = self._profile[1]
            for c, p in zip(cols, profile):
                if c < now:
                    s.fill(self._mix(PAL["dim"], PAL["orange"], p), (c, by + 1, 1, bh - 2))
                elif p > 0:
                    s.fill(self._mix(PAL["panel2"], shade(PAL["orange"], 0.6), p), (c, by + 1, 1, bh - 2))
        s.fill(PAL["white"], (now, by - 1, 1, bh + 2))

        frozen = self.mode == "fair" and self.screen == "play" and not self.time_flows()
        col = PAL["cyan"] if frozen else PAL["white"]
        label = "TIME LEFT"
        if t >= T:
            text, col = "+" + self.mmss(t - T), PAL["red"]
            label = "OVERTIME"
        else:
            left = int(math.ceil((T - t - self.frac()) * self.dt_s))
            text = f"{left // 60}:{left % 60:02d}"
        if frozen and not self.paused and int(self.clock_t) % 2:
            label = "HOLD SPACE TO WAIT"
        self.font.draw(s, label, (192, 3), col if frozen else PAL["grey"], align="center")
        self.font.draw(s, text, (192, 12), col, scale=2, align="center")
        self.font.draw(s, "‖" if frozen or self.paused else "▶",
                       (192 - self.font.width(text, 2) // 2 - 9, 15), col)

        self.font.draw(s, "SCORE", (L.W - 4, 3), PAL["grey"], align="right")
        self.font.draw(s, f"{self.sim.points:.0f}", (L.W - 4, 12), PAL["yellow"], scale=2, align="right")

    def _draw_rank(self):
        s, t = self.low, self.sim.env.t
        s.fill(PAL["panel2"], (0, L.RANK_Y, L.W, L.RANK_H))
        board = [(self.player_name, self.sim.points, True)]
        board += [(name.upper(), ghost.points_at(t), False) for name, ghost in self.ghosts.items()]
        board.sort(key=lambda p: -p[1])
        place = [p[2] for p in board].index(True) + 1
        x = 4 + self.font.draw(s, f"RANK {place}/{len(board)}", (4, L.RANK_Y + 2), PAL["yellow"]) + 12
        for i, (name, points, me) in enumerate(board):
            text = f"{i + 1}.{name} {points:.0f}"
            if x + self.font.width(text) > L.W - 2:
                break
            x += self.font.draw(s, text, (x, L.RANK_Y + 2), PAL["yellow"] if me else PAL["white"]) + 12

    def _step_box(self, x, y, letter, color, state):
        s = self.low
        if state == "todo":
            s.fill(PAL["paper_dark"], (x, y, 9, 9))
            self.font.draw(s, letter, (x + 4, y + 1), shade(PAL["paper_dark"], 0.7), align="center")
            return
        edge = PAL["ink"]
        if state == "run" and int(self.clock_t * 4) % 2 == 0:
            edge = PAL["orange"]
        s.fill(edge, (x, y, 9, 9))
        s.fill(color, (x + 1, y + 1, 7, 7))
        dark = sum(color) < 400
        self.font.draw(s, letter, (x + 4, y + 1), PAL["white"] if dark else PAL["ink"], align="center")

    def _draw_ticket(self, k):
        s, env = self.low, self.sim.env
        tx, ty = 1 + k * (L.TICKET_W + L.TICKET_GAP), L.RAIL_Y
        o = self.order(self.rail[k]) if self.rail[k] is not None else None
        if o is None:
            s.fill(PAL["edge_dark"], (tx, ty, L.TICKET_W, L.RAIL_H))
            s.fill(PAL["panel2"], (tx + 1, ty + 1, L.TICKET_W - 2, L.RAIL_H - 2))
            self.font.draw(s, str(k + 1), (tx + L.TICKET_W // 2, ty + 14), PAL["dim"], align="center")
            return
        t = env.t
        wait = o.wait(t)
        u = self.urgency(wait)
        delivering = o.order_id in gs.delivering_ids(env)
        border = PAL["ink"]
        if self.autopilot is None:
            if self.carry == o.order_id:
                border = PAL["cyan"]
            elif self.carry is None and self.selected() is o:
                border = PAL["yellow"]
        s.fill(border, (tx, ty, L.TICKET_W, L.RAIL_H))
        inset = 1 if border == PAL["ink"] else 2
        s.fill(PAL["paper_red"] if u == 3 else PAL["paper"],
               (tx + inset, ty + inset, L.TICKET_W - 2 * inset, L.RAIL_H - 2 * inset))

        self.font.draw(s, o.drink.upper(), (tx + L.TICKET_W // 2, ty + 3), PAL["ink"], align="center")
        s.fill(PAL["ink"], (tx + 3, ty + 12, 8, 9))
        self.font.draw(s, str(k + 1), (tx + 7, ty + 13), PAL["white"], align="center")
        x = tx + 14
        for j, ingredient in enumerate(RECIPES[o.drink]):
            if delivering or (o.in_dispenser() and (j < o.step or (j == o.step and o.step_done(t)))):
                state = "done"
            elif o.in_dispenser() and j == o.step:
                state = "run"
            else:
                state = "todo"
            self._step_box(x, ty + 12, ingredient[0], INGREDIENT[ingredient], state)
            x += 11
        self._step_box(x, ty + 12, "✓", PAL["green"], "run" if delivering else "todo")
        s.blit(self.art.drink_icon[o.drink], (tx + 51, ty + 12))

        self._bar(tx + 3, ty + 23, L.TICKET_W - 6, 3, wait / (6.0 * self.tpm), URGENCY_COLORS[u], PAL["paper_dark"])
        self.font.draw(s, self.mmss(wait), (tx + 4, ty + 27), PAL["ink"])
        penalty = self.p_alpha * wait ** 2
        shown = f"-{penalty:.0f}" if penalty < 999.5 else f"-{penalty / 1000:.1f}K"
        self.font.draw(s, shown, (tx + L.TICKET_W - 4, ty + 27),
                       (150, 50, 46) if penalty >= 0.5 else PAL["paper_dark"], align="right")

    def context_hint(self):
        """What the keys do right here, right now."""
        env = self.sim.env
        st = self.station()
        if self.autopilot is not None:
            return f"WATCHING {self.player_name} PLAY", PAL["white"]
        if self.carry is not None:
            o = self.order(self.carry)
            dest = gs.destination(env, o)
            shot = "  (USES A SHOT)" if gs.uses_shot(env, o) else ""
            if st == dest:
                if self.sim.can(env.orders.index(o)):
                    what = f"SERVE {self.label(o)}" if dest == "PICKUP" else f"PUT IN {dest}"
                    return f"[E] {what}{shot}", PAL["yellow"]
                if self.sim.arm_busy():
                    return "ARM BUSY...", PAL["grey"]
                return f"{dest} IS OCCUPIED", PAL["red"]
            arrow = "▶" if self.station_x[dest] > self.px else "◀"
            if st == self.carry_src:
                return f"[E] PUT BACK, OR CARRY TO {dest} {arrow}", PAL["white"]
            return f"CARRY {self.label(o)} TO {dest} {arrow}{shot}", PAL["white"]
        if st == "CUPS":
            o = self.selected()
            if o is None:
                return "NO WAITING ORDERS", PAL["grey"]
            return f"[E] CUP FOR {self.label(o)}   [W/S] OTHER ORDER", PAL["yellow"]
        if st in env.unit_idx:
            occ = env.dispensers[env.unit_idx[st]].occupant
            if occ is None:
                if self.unit_kind[st] == "COFFEE" and self.sim.can(env.PRE_SHOT):
                    if st == gs.shot_station(env):
                        return f"[F] PRE-PULL A SHOT (KEEPS {self.mmss(env.TAU)})", PAL["yellow"]
                    return f"{st}: EMPTY   (SHOTS ARE PULLED AT {gs.shot_station(env)})", PAL["grey"]
                return f"{st}: EMPTY", PAL["grey"]
            if occ == "SHOT":
                return "PULLING A SHOT...", PAL["grey"]
            o = self.order(occ)
            if o.step_done(env.t):
                return f"[E] TAKE {self.label(o)}", PAL["yellow"]
            return f"{self.label(o)}: NOT READY YET", PAL["grey"]
        if st == "PICKUP":
            return "BRING FINISHED DRINKS HERE", PAL["grey"]
        return "[A/D] WALK   [E] USE   [H] HELP", PAL["grey"]

    def _draw_hint(self):
        s = self.low
        s.fill(PAL["panel"], (0, L.HINT_Y, L.W, L.H - L.HINT_Y))
        s.fill(PAL["edge"], (0, L.HINT_Y, L.W, 1))
        text, col = (self.msg, PAL["orange"]) if self.msg_t > 0 else self.context_hint()
        self.font.draw(s, text, (4, L.HINT_Y + 4), col)
        status = {"fair": "FAIR", "arcade": "ARCADE", "watch": "WATCH"}[self.mode]
        self.font.draw(s, f"{status}  SPEED {self.speed_idx + 1}/5", (L.W - 4, L.HINT_Y + 4), PAL["dim"], align="right")

    def _draw_controls(self, x, y):
        for i, (keys, what) in enumerate(CONTROLS):
            self.font.draw(self.low, keys, (x, y + i * 9), PAL["yellow"])
            self.font.draw(self.low, what, (x + 76, y + i * 9), PAL["white"])

    def _draw_scoring(self, cx, y):
        self.font.draw(self.low, f"SCORE: +{self.p_deliver:.0f} A DRINK, MINUS A WAIT PENALTY THAT GROWS", (cx, y),
                       PAL["grey"], align="center")
        self.font.draw(self.low, f"QUADRATICALLY. -{self.p_balk:.0f} A LOST CUSTOMER, -{self.p_waste:.0f} A WASTED SHOT.",
                       (cx, y + 9), PAL["grey"], align="center")

    def _draw_title(self):
        s = self.low
        s.blit(self.dim, (0, 0))
        self._panel(28, 14, 328, 186)
        s.blit(pygame.transform.scale(self.art.robot[0], (28, 40)), (44, 20))
        s.blit(pygame.transform.scale(self.art.robot_flip[0], (28, 40)), (312, 20))
        self.font.draw(s, "ROBO BARISTA", (192, 22), PAL["yellow"], scale=3, align="center", shadow=PAL["ink"])
        self.font.draw(s, "CAN YOU BEAT THE ALGORITHMS?", (192, 50), PAL["white"], align="center")
        modes = [("[1] FAIR", "TIME WAITS FOR YOUR MOVE. FAIR COMPARISON."),
                 ("[2] ARCADE", "THE CLOCK NEVER STOPS. JUST FOR FUN.")]
        for i, (name, what) in enumerate(modes):
            chosen = i == self.title_choice
            y = 66 + i * 11
            if chosen:
                s.fill(PAL["panel2"], (38, y - 2, 308, 11))
                self.font.draw(s, "▶", (42, y), PAL["yellow"])
            self.font.draw(s, name, (52, y), PAL["yellow"] if chosen else PAL["grey"])
            self.font.draw(s, what, (116, y), PAL["white"] if chosen else PAL["dim"])
        self._draw_controls(52, 94)
        self._draw_scoring(192, 162)
        if int(self.clock_t * 2) % 2 == 0:
            self.font.draw(s, "PRESS ENTER TO START", (192, 185), PAL["yellow"], align="center")
        rivals = ", ".join(n.upper() for n in self.opponent_names) or "NONE"
        extra = "   RUSH: HIDDEN" if self.hidden else ""
        self.font.draw(s, f"RIVALS: {rivals}   CUSTOMERS: SEED {self.seed}{extra}", (192, L.HINT_Y + 4), PAL["dim"],
                       align="center")

    def _draw_help(self):
        s = self.low
        s.blit(self.dim, (0, 0))
        self._panel(28, 50, 328, 132)
        self.font.draw(s, "HOW TO PLAY", (192, 56), PAL["yellow"], align="center")
        self._draw_controls(52, 70)
        self._draw_scoring(192, 140)
        self.font.draw(s, "PRESS ANY KEY", (192, 166), PAL["yellow"], align="center")

    def _draw_pause(self):
        s = self.low
        s.blit(self.dim, (0, 0))
        self._panel(56, 86, 272, 46)
        self.font.draw(s, "PAUSED", (192, 92), PAL["yellow"], scale=2, align="center")
        self.font.draw(s, "[P] RESUME  [R] RESTART  [N] NEW SHIFT  [Q] QUIT", (192, 116), PAL["white"], align="center")

    def _draw_results(self):
        s = self.low
        s.blit(self.dim, (0, 0))
        self._panel(20, 40, 344, 158)
        self.font.draw(s, "SHIFT OVER", (192, 46), PAL["yellow"], scale=2, align="center", shadow=PAL["ink"])
        rows = self.results
        place = [r["player"] for r in rows].index(self.player_name) + 1
        if len(rows) == 1:
            verdict = "NO RIVALS THIS TIME"
        elif place == 1:
            verdict = f"{self.player_name} BEAT EVERY ALGORITHM!" if not self.watch else f"{self.player_name} WINS"
        else:
            verdict = f"{self.player_name} PLACED {place} OF {len(rows)}. BEST: {rows[0]['player']}"
        self.font.draw(s, verdict, (192, 65), PAL["white"], align="center")

        cols = [("#", 32, "left"), ("PLAYER", 44, "left"), ("SCORE", 136, "right"), ("DRINKS", 180, "right"),
                ("AVG WAIT", 234, "right"), ("P95 WAIT", 288, "right"), ("LOST", 320, "right"), ("WASTE", 356, "right")]
        for name, x, align in cols:
            self.font.draw(s, name, (x, 80), PAL["grey"], align=align)
        s.fill(PAL["edge"], (30, 89, 324, 1))
        shown = rows[:6] if place <= 6 else rows[:5] + [rows[place - 1]]
        for i, r in enumerate(shown):
            y = 93 + i * 10
            me = r["player"] == self.player_name
            col = PAL["yellow"] if me else PAL["white"]
            if me:
                s.fill(PAL["panel2"], (28, y - 2, 328, 10))
            avg, p95 = r["mean_wait_min"], r["p95_wait_min"]
            cells = [str(rows.index(r) + 1), r["player"], f"{r['points']:.0f}", str(r["delivered"]),
                     "-" if avg != avg else self.mmss(avg * self.tpm), "-" if p95 != p95 else self.mmss(p95 * self.tpm),
                     str(r["lost"]), str(r["waste"])]
            for (name, x, align), cell in zip(cols, cells):
                self.font.draw(s, cell, (x, y), col, align=align)

        if self.mode == "fair":
            note, ncol = "FAIR MODE: SAME RULES, CUSTOMERS AND SCORE AS THE ALGORITHMS", PAL["cyan"]
        elif self.mode == "arcade":
            note, ncol = "ARCADE MODE: REAL TIME, NOT A 1:1 COMPARISON", PAL["orange"]
        else:
            note, ncol = f"SEED {self.seed}", PAL["grey"]
        if self.hidden:
            r0, r1 = self.sim.env._rush
            clock = lambda tick: f"{8 + int(tick * self.dt_s) // 3600}:{int(tick * self.dt_s) % 3600 // 60:02d}"  # noqa: E731
            note = f"THE RUSH WAS {clock(r0)} TO {clock(r1)}.  " + note.split(":")[0]
        self.font.draw(s, note, (192, 160), ncol, align="center")
        if self.saved_path is not None:
            self.font.draw(s, f"SAVED: RESULTS/HUMAN/{self.saved_path.name.upper()}", (192, 170), PAL["dim"], align="center")
        keys = "[R] SAME CUSTOMERS AGAIN   [N] NEW SHIFT   [ESC] QUIT"
        self.font.draw(s, keys, (192, 184), PAL["yellow"], align="center")

    # ------------------------------------------------------------------ window, input, main loop
    def _present(self):
        if self.window is not None:
            self.window.blit(pygame.transform.scale(self.low, self.window.get_size()), (0, 0))
            pygame.display.flip()

    def _splash(self, text):
        if self.window is None:
            return
        self.low.fill(PAL["panel"])
        self.font.draw(self.low, text, (L.W // 2, L.H // 2 - 4), PAL["white"], align="center")
        self._present()
        pygame.event.pump()

    def key(self, k):
        if self.screen == "title":
            if k in (pygame.K_1, pygame.K_UP, pygame.K_LEFT, pygame.K_w):
                self.title_choice = 0
            elif k in (pygame.K_2, pygame.K_DOWN, pygame.K_RIGHT, pygame.K_s):
                self.title_choice = 1
            elif k in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE, pygame.K_e):
                self.start(mode=("fair", "arcade")[self.title_choice])
            elif k in (pygame.K_ESCAPE, pygame.K_q):
                self.running = False
        elif self.screen == "results" or self.paused:
            if k == pygame.K_r:
                self.start()
            elif k == pygame.K_n:
                self.start(seed=self.seed + 1)
            elif k == pygame.K_t and not self.watch:
                self.screen = "title"
            elif k == pygame.K_q or (k == pygame.K_ESCAPE and self.screen == "results"):
                self.running = False
            elif k in (pygame.K_p, pygame.K_ESCAPE):
                self.paused = False
        elif self.show_help:
            self.show_help = False
        elif k in (pygame.K_p, pygame.K_ESCAPE):
            self.paused = True
        elif k in (pygame.K_h, pygame.K_TAB):
            self.show_help = True
        elif k in (pygame.K_MINUS, pygame.K_KP_MINUS, pygame.K_LEFTBRACKET):
            self.speed_idx = max(0, self.speed_idx - 1)
        elif k in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS, pygame.K_RIGHTBRACKET):
            self.speed_idx = min(4, self.speed_idx + 1)
        elif self.autopilot is not None:
            return
        elif k in (pygame.K_e, pygame.K_RETURN, pygame.K_KP_ENTER):
            self.interact()
        elif k == pygame.K_f:
            self.pull_shot()
        elif k in (pygame.K_q, pygame.K_BACKSPACE):
            self.cancel()
        elif k in (pygame.K_UP, pygame.K_w):
            self.cycle(-1)
        elif k in (pygame.K_DOWN, pygame.K_s):
            self.cycle(1)
        elif pygame.K_1 <= k <= pygame.K_6:
            self.pick_number(k - pygame.K_1)
        elif k == pygame.K_SPACE and self.mode == "fair" and self.sim.at_decision():
            self.wait_tick()        # a tap while the clock is already running is not stored

    def run(self):
        clock = pygame.time.Clock()
        while self.running:
            dt = min(clock.tick(60) / 1000.0, 0.1)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False
                elif event.type == pygame.KEYDOWN:
                    self.key(event.key)
            pressed = pygame.key.get_pressed()
            self.held = {"left": pressed[pygame.K_LEFT] or pressed[pygame.K_a],
                         "right": pressed[pygame.K_RIGHT] or pressed[pygame.K_d],
                         "wait": pressed[pygame.K_SPACE]}
            self.update(dt)
            self.draw()
            self._present()
        pygame.quit()


def config_from_args(args):
    """Config for the shift: --rush, --minutes (rush window and hidden range are scaled) and --hidden."""
    overrides = {}
    if args.rush is not None:
        overrides["demand.rush_rate_per_min"] = args.rush
    base = load_config(args.config)
    full = base["time"]["episode_minutes"]
    minutes = args.minutes if args.minutes is not None else full
    start, end = base["demand"]["rush_window_min"]
    hidden_range = base["demand"].get("rush_start_range_min")
    if args.hidden and hidden_range is None:
        hidden_range = [full / 6, full / 2]                 # minute 10 to 30 of a 60-minute shift
    if args.minutes is not None:
        start, end = int(round(start * minutes / full)), int(round(end * minutes / full))
        overrides["time.episode_minutes"] = minutes
        overrides["demand.rush_window_min"] = [start, end]
    if hidden_range is not None:
        lo = int(round(hidden_range[0] * minutes / full))
        hi = min(int(round(hidden_range[1] * minutes / full)), minutes - (end - start))
        overrides["demand.rush_start_range_min"] = [min(lo, hi), hi]
    return load_config(args.config, overrides or None)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Robo Barista: run the café yourself and compare with the project's policies.")
    parser.add_argument("--config", default=str(REPO / "configs" / "default.yaml"))
    parser.add_argument("--seed", type=int, default=None, help="customer stream (default: first evaluation seed)")
    parser.add_argument("--mode", choices=["fair", "arcade"], default=None, help="start directly in this mode")
    parser.add_argument("--opponents", nargs="*", default=None, metavar="POLICY",
                        help=f"rival policies (default: {' '.join(DEFAULT_OPPONENTS)})")
    parser.add_argument("--watch", default=None, metavar="POLICY", help="watch a policy play instead of playing")
    parser.add_argument("--rush", type=float, default=None, help="override demand.rush_rate_per_min")
    parser.add_argument("--hidden", action="store_true",
                        help="hidden rush: its start is random (minute 10 to 30 of a 60-minute shift) and not shown")
    parser.add_argument("--minutes", type=int, default=None, help="shorter shift; the rush window is scaled")
    parser.add_argument("--scale", type=int, default=None, help="window zoom (default: fit the screen)")
    parser.add_argument("--no-save", action="store_true", help="do not write results/human/*.csv")
    args = parser.parse_args(argv)

    config = config_from_args(args)

    game = Game(config, seed=args.seed, mode=args.mode or "fair", opponents=args.opponents,
                watch=args.watch, scale=args.scale, save=not args.no_save)
    if args.watch or args.mode:
        game.start()
    game.run()


if __name__ == "__main__":
    main()
