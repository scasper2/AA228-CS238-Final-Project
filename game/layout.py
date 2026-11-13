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
