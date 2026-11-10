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
DISPENSER = {"COFFEE": 0, "WATER": 1, "MILK": 2, "FOAM": 3}

DRINKS = ["espresso", "americano", "cappuccino", "latte"]

RECIPES = {"espresso": ["COFFEE"],
           "americano": ["COFFEE", "WATER"],
           "cappuccino": ["COFFEE", "FOAM"],
           "latte": ["COFFEE", "MILK"]}

def dispense_durations(config):
    dispense = [0] * len(DISPENSER)
    dispense[DISPENSER["COFFEE"]] = config["cafe"]["dispense_ticks"]["coffee"]
    dispense[DISPENSER["WATER"]] = config["cafe"]["dispense_ticks"]["water"]
    dispense[DISPENSER["MILK"]] = config["cafe"]["dispense_ticks"]["milk"]
    dispense[DISPENSER["FOAM"]] = config["cafe"]["dispense_ticks"]["foam"]
    return (dispense, config["cafe"]["move_ticks"], config["cafe"]["deliver_ticks"])

def remaining_time_drink(drink: str, k, steps):
      time = 0

      for i in range(k, len(RECIPES[drink])):
            time += steps[1] + steps[0][DISPENSER[RECIPES[drink][i]]]
      time += steps[2]
      return time
