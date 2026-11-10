from pathlib import Path
import yaml
from barista.env.recipes import RECIPES, DRINKS, dispense_durations, remaining_time_drink
from barista.env.entities import Order, ShotBuffer, DispenserState
import pytest


CONFIG = yaml.safe_load(open(Path(__file__).parents[1] / "configs" / "default.yaml"))
T = dispense_durations(CONFIG)

def new_latte():
    return Order(order_id=1, drink="latte", arrival=0, belief=0.3, _ptype="patient", _patience=50)

def new_esp():
    return Order(order_id=1, drink="espresso", arrival=0, belief=0.3, _ptype="patient", _patience=50)

def test_not_started():
    o = new_latte()
    assert not o.in_dispenser()

def test_started():
    o = new_latte()
    o.location, o.step, o.ready_at = "COFFEE", 0, 8
    assert o.in_dispenser()

def test_waittime():
    o = new_latte()
    assert o.wait(10) == 10

def test_queue_never_done():
    o = new_latte()
    assert o.step_done(100) == False

def test_step_running():
    o = new_latte()
    o.location, o.step, o.ready_at = RECIPES["latte"][0], 0, 8
    assert o.step_done(5) == False

def test_step_done():
    o = new_latte()
    o.location, o.step, o.ready_at = RECIPES["latte"][0], 0, 8
    assert o.step_done(8) == True

def test_next_target():
    o = new_latte()
    assert o.next_target() == RECIPES["latte"][0]

def test_last_step():
    o = new_latte()
    o.location, o.step, o.ready_at = RECIPES["latte"][0], 0, 8
    assert o.next_target() == RECIPES["latte"][1]

def test_espresso():
    o = new_esp()
    o.location, o.step, o.ready_at = RECIPES["latte"][0], 0, 6
    assert o.next_target() == "deliver"

def test_remaining_time_queue():
    o = new_latte()
    assert o.remaining_time(0, T) == 11

def test_remaining_time_coffee_running():
    o = new_latte()
    o.location, o.step, o.ready_at = RECIPES["latte"][0], 0, 8
    assert o.remaining_time(3, T) == 10

def test_remaining_time_coffee_done():
    o = new_latte()
    o.location, o.step, o.ready_at = RECIPES["latte"][0], 0, 8
    assert o.remaining_time(9, T) == 5

def test_remaining_time_milk_running():
    o = new_latte()
    o.location, o.step, o.ready_at = RECIPES["latte"][1], 1, 12 
    assert o.remaining_time(10, T) == 3

def test_only_deliver():
    o = new_latte()
    o.location, o.step, o.ready_at = RECIPES["latte"][1], 1, 12
    assert o.remaining_time(14, T) == 1
    
def new_buffer():
    return ShotBuffer()

def test_new_buffer_empty():
    b = new_buffer()
    assert b.__len__() == 0

def test_add_shot():
    b = new_buffer()
    b.add(0)
    b.add(20)
    assert b.__len__() == 2

def test_rem_oldest():
    b = new_buffer()
    b.add(0)
    b.add(20)
    assert b.pop_oldest() == 0 and b.created[0] == 20

def test_expiring():
    b = new_buffer()
    b.add(0)
    b.add(20)
    assert b.expire(30, 24) == 1 and b.created[0] == 20

def test_not_expiring():
    b = new_buffer()
    b.add(0)
    assert b.expire(24, 24) == 0 and b.__len__() == 1

def test_barely_expiring():
    b = new_buffer()
    b.add(0)
    assert b.expire(25, 24) == 1 and b.__len__() == 0

def test_empty_buffer():
    b = new_buffer()
    assert b.expire(100, 24) == 0
    
def test_ind_buffer():
    a = new_buffer()
    b = new_buffer()
    a.add(0)
    assert a.__len__() == 1 and b.__len__() == 0

def test_pop_empty_raises():
    b = new_buffer()
    with pytest.raises(IndexError):
        b.pop_oldest()
    
def new_disp(busy_until=0, occupant=None):
    return DispenserState(busy_until, occupant)

def test_new_disp_free():
    d = new_disp()
    assert d.free() == True

def test_running_cup_blocks_disp():
    o = new_latte()
    d = new_disp(busy_until=6, occupant=o.order_id)
    assert d.free() == False

def test_done_cup_blocks_disp():
    o = new_latte()
    d = new_disp(busy_until=6, occupant=o.order_id)
    assert d.free() == False

def test_disp_shot_running():
    d = new_disp(busy_until=5, occupant="SHOT")
    assert d.free() == False

def test_disp_freed():
    d = new_disp()
    d.occupant = 1
    d.occupant = None
    assert d.free() == True
    
def test_disp_default():
    d = new_disp()
    assert d.busy_until == 0