"""Screen layout in internal pixels (the window shows this surface scaled by an integer factor)."""

W, H = 384, 216

TOP_H = 30                   # clock, time left, score
RANK_Y, RANK_H = 30, 11      # live ranking against the algorithms
RAIL_Y, RAIL_H = 42, 36      # order tickets
TICKET_W, TICKET_GAP = 62, 2

WALL_Y = 79                  # back wall with the machines
ARROW_Y = 80                 # "bring it here" arrow
SIGN_Y = 88                  # station names
MACH_Y = 96                  # machines are 30 x 26
LANE_Y = 122                 # floor the barista walks on
PLAYER_Y = 146               # barista's feet
COUNTER_Y = 148
CUST_Y = 159                 # customer area
BUBBLE_Y = 161
CUST_SPRITE_Y = 175
HINT_Y = 202                 # context hint

STATIONS = [("CUPS", 34), ("COFFEE", 86), ("WATER", 164), ("MILK", 216), ("FOAM", 268), ("PICKUP", 338)]
STATION_X = dict(STATIONS)
SHELF_X, SHELF_Y = 127, 113  # shelf for pre-pulled shots
REACH = 13                   # how close the barista must stand to use a station
QUEUE_X0, QUEUE_DX = 338, 34 # customers queue from the pickup point to the left


MACH_W = 30                  # width of a machine sprite
MAX_COFFEE_MACHINES = 3      # more do not fit on the 384 px wide screen


def station_layout(units, unit_kind, text_width):
    """
    Stations (name, x) from left to right and the x of the shot shelf, for the env's units.

    One coffee machine gives the classic layout above. With more, the coffee machines stand side by
    side between the cup tower and the shelf, and everything is spread evenly; PICKUP stays where the
    customer queue starts. `text_width(name)` is the pixel width of a sign.
    """
    coffee = [u for u in units if unit_kind[u] == "COFFEE"]
    if len(coffee) == 1:
        return list(STATIONS), SHELF_X
    if len(coffee) > MAX_COFFEE_MACHINES:
        raise ValueError(f"the game can show at most {MAX_COFFEE_MACHINES} coffee machines, got {len(coffee)}")
    rest = [u for u in units if unit_kind[u] != "COFFEE"]
    names = ["CUPS"] + coffee + ["SHOTS"] + rest
    widths = [max(MACH_W if n != "SHOTS" else 22, text_width(n) + 6) for n in names]
    left, right = 3, STATION_X["PICKUP"] - (text_width("PICKUP") + 6) // 2 - 1
    gap = (right - left - sum(widths)) / (len(names) - 1)
    if gap < 0:
        raise ValueError("the stations do not fit on the screen")
    stations, shelf_x, x = [], SHELF_X, float(left)
    for name, w in zip(names, widths):
        centre = int(round(x + w / 2))
        if name == "SHOTS":
            shelf_x = centre
        else:
            stations.append((name, centre))
        x += w + gap
    return stations + [("PICKUP", STATION_X["PICKUP"])], shelf_x
