"""
Static café layout: dispenser kinds, drinks, recipes and timings.

DISPENSER   kind -> index: COFFEE 0, WATER 1, MILK 2, FOAM 3
DRINKS      espresso, americano, cappuccino, latte
RECIPES     espresso [COFFEE], americano [COFFEE, WATER], cappuccino [COFFEE, FOAM], latte [COFFEE, MILK]

dispense_durations(config) -> (dispense ticks per kind, MOVE, DELIVER), read from config["cafe"]
    (defaults: coffee 5, water 2, milk 3, foam 4, MOVE 1, DELIVER 1; all deterministic)
remaining_time_drink(drink, k, timings) -> processing ticks from recipe step k to the delivery
    (whole drink: espresso 7, americano 10, cappuccino 12, latte 11)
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
