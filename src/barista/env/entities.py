"""
Plain data containers used by CafeEnv. No dynamics here.

TODO
[ ] Order: drink, arrival tick, recipe step index, location (queue / dispenser m / done),
    ready_at tick, hidden patience type, belief P(impatient)
      helpers: remaining_steps(), remaining_time(dispense_times), is_finished()
[ ] Dispenser state: busy_until tick, occupying order id (or None)
[ ] ShotBuffer: list of creation ticks; pop_oldest(), expire(t, TAU) -> number discarded
"""
