"""
Plain data containers used by CafeEnv. No dynamics here: the env changes these objects,
policies only read them.

Order (one customer's ticket)
  fields:  order_id, drink, arrival (tick),
           belief, _ptype, _patience = legacy fields of the old patience model, unused,
           step      = index of the recipe step the cup is currently in (0 while in the queue),
           location  = None (in the queue or being delivered) or the name of the unit the cup stands in,
           ready_at  = absolute tick when the current dispenser finishes
                       (= tick the cup was placed + MOVE + dispense time; reset on every move)
  methods: wait(t), in_dispenser(), step_done(t), next_target() -> dispenser kind | "deliver",
           remaining_time(t, timings) = pure processing time left (ignores queues, >= DELIVER)

DispenserState
  fields:  occupant   = None | order_id (cup inside) | "SHOT" (shot being pulled)
           busy_until = absolute tick when the current content is done
                        (for a cup: equal to that order's ready_at)
  methods: free() = occupant is None   (independent of t: a finished cup still blocks)
  The env releases a "SHOT" by itself once t >= busy_until (the shot goes to the ShotBuffer).

ShotBuffer (the shelf)
  created = ticks at which the shots were finished (the expiry clock starts then)
  methods: add(t), pop_oldest(), expire(t, tau) -> number discarded, __len__()
"""

from dataclasses import dataclass
from collections import deque
from barista.env.recipes import RECIPES, remaining_time_drink
@dataclass
class Order:
    order_id: int
    drink: str
    arrival: int
    belief: float
    _ptype: str
    _patience: int
    step: int = 0
    location: str | None = None
    ready_at: int | None = None

    def wait(self, t):
      return t - self.arrival

    def in_dispenser(self):
      return self.location is not None
    
    def step_done(self, t):
      if self.location is None:
        return False
      else:
        return t >= self.ready_at
    
    def next_target(self):
      recipe = RECIPES[self.drink]
      if self.location is None:
        return recipe[0]
      elif self.step + 1 < len(recipe):
        return recipe[self.step + 1]
      else:
        return "deliver"
      

    def remaining_time(self, t, timings):
        if self.location is None:
          return remaining_time_drink(self.drink, 0, timings)
        remaining_in_making = max(0, self.ready_at - t)
        return remaining_in_making + remaining_time_drink(self.drink, self.step + 1, timings)

@dataclass
class DispenserState:
  busy_until: int = 0
  occupant: int | str | None = None
  
  def free(self):
    return self.occupant is None

class ShotBuffer:
  def __init__(self):
    self.created = deque([])
  
  def add(self, t):
    self.created.append(t)
  
  def pop_oldest(self):
    if len(self.created) > 0:
      return self.created.popleft() 
    else:
      raise IndexError("pop_oldest() on empty ShotBuffer")

  def expire(self, t, tau):
    exp = 0
    while self.created and t - self.created[0]  > tau:
      self.created.popleft()
      exp += 1
    return exp
  
  def __len__(self):
    return len(self.created)