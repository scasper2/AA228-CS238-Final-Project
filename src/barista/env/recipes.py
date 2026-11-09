"""
Static café layout: dispensers, drinks, recipes, and timings.

TODO
[ ] dispenser ids: COFFEE, WATER, MILK, FOAM
[ ] recipes:
      espresso   -> [COFFEE]
      americano  -> [COFFEE, WATER]
      cappuccino -> [COFFEE, FOAM]
      latte      -> [COFFEE, MILK]
[ ] dispense times in ticks (read from config; defaults COFFEE 5, WATER 2, MILK 3, FOAM 4)
[ ] arm times: MOVE = 1 tick, DELIVER = 1 tick
[ ] optional small noise on dispense times (e.g. +0/+1 tick)
"""
