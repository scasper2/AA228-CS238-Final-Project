from pathlib import Path
import yaml
from barista.env.recipes import RECIPES, DRINKS, dispense_durations, remaining_time_drink

CONFIG = yaml.safe_load(open(Path(__file__).parents[1] / "configs" / "default.yaml"))
T = dispense_durations(CONFIG)

def test_espresso_total():    
    assert remaining_time_drink("espresso", 0, T) == 7

def test_latte_total():
    assert remaining_time_drink("latte", 0, T) == 11

def test_latte_after_coffee():
    assert remaining_time_drink("latte", 1, T) == 5

def test_only_deliver():
    assert remaining_time_drink("americano", 2, T) == 1

def test_all_drinks_have_recipe():
    assert set(RECIPES) == set(DRINKS)