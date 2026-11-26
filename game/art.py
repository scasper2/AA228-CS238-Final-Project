"""Pixel art built from code: palette, sprites, machines and the static scene (no image files)."""
import pygame

from barista.env.recipes import RECIPES

from game import layout as L

PAL = {
    "ink": (24, 20, 37),
    "panel": (33, 30, 51), "panel2": (46, 42, 70), "edge": (92, 86, 130), "edge_dark": (18, 16, 30),
    "white": (236, 236, 228), "grey": (158, 160, 174), "dim": (98, 98, 122),
    "yellow": (255, 205, 80), "orange": (240, 150, 60), "red": (226, 88, 80),
    "green": (116, 200, 110), "blue": (96, 170, 240), "cyan": (110, 220, 235),
    "paper": (232, 220, 190), "paper_dark": (196, 182, 150), "paper_red": (242, 188, 168),
    "wall": (58, 66, 88), "wall_dark": (46, 53, 72), "wall_light": (74, 84, 110),
    "floor_a": (152, 114, 80), "floor_b": (142, 105, 72), "floor_mat": (176, 140, 102),
    "tile_a": (206, 196, 170), "tile_b": (190, 180, 154),
    "wood": (172, 124, 78), "wood_dark": (120, 82, 54), "wood_light": (200, 154, 104),
    "coffee": (124, 78, 48), "crema": (196, 150, 96), "water": (86, 156, 224),
    "milk": (244, 244, 236), "foam": (250, 222, 150),
    "steel": (74, 80, 98), "steel_light": (126, 134, 156),
}
INGREDIENT = {"COFFEE": PAL["coffee"], "WATER": PAL["water"], "MILK": PAL["milk"], "FOAM": PAL["foam"]}


def shade(color, factor):
    return tuple(max(0, min(255, int(c * factor))) for c in color)


def sprite(rows, colors):
    """Surface from rows of characters; '.' is transparent, every other character is a palette key."""
    w = len(rows[0])
    surf = pygame.Surface((w, len(rows)), pygame.SRCALPHA)
    for y, row in enumerate(rows):
        if len(row) != w:
            raise ValueError(f"sprite row {y} is {len(row)} wide, expected {w}: {row!r}")
        for x, ch in enumerate(row):
            if ch != ".":
                surf.set_at((x, y), colors[ch])
    return surf


ROBOT = [
    "......oo......",
    ".....oyyo.....",
    "......oo......",
    "...oooooooo...",
    "..owwwwwwwwo..",
    "..owccccccgo..",
    "..owceccecgo..",
    "..owccccccgo..",
    "..owwwwwwggo..",
    "...oooooooo...",
    "..oaaaaaaaAo..",
    ".owaaaaaaaAgo.",
    ".owaayyaaaAgo.",
    ".owaaaaaaaAgo.",
    "..oaaaaaaAAo..",
    "..oddddddddo..",
    "...oooooooo...",
]
ROBOT_LEGS = [
    ["...ogo..ogo...", "...ogo..ogo...", "...ooo..ooo..."],   # standing
    ["...ogo..ogo...", "...ooo..ogo...", "........ooo..."],   # step left
    ["...ogo..ogo...", "...ogo..ooo...", "...ooo........"],   # step right
]
ROBOT_COLORS = {"o": PAL["ink"], "w": (214, 222, 230), "g": (160, 170, 184), "d": (88, 96, 112),
                "c": (40, 52, 72), "e": (120, 230, 255), "y": PAL["yellow"],
                "a": (60, 150, 120), "A": (44, 118, 96)}

CUSTOMER = [
    "...oooooo...",
    "..ohhhhhho..",
    "..ohhhhhho..",
    "..ohssssho..",
    "..osesseso..",
    "..osssssso..",
    "...osssso...",
    "..oottttoo..",
    ".otttttttTo.",
    ".otttttttTo.",
    ".ostttttTso.",
    "..otttttTo..",
    "..oppppppo..",
    "..oppppppo..",
    "..oppooppo..",
    "..oppooppo..",
    "..obboobbo..",
    "..ooo..ooo..",
]
LOOKS = [  # hair, skin, shirt, trousers
    ((60, 40, 30), (236, 188, 150), (200, 80, 80), (60, 70, 110)),
    ((230, 200, 90), (244, 206, 170), (80, 140, 200), (70, 70, 80)),
    ((30, 30, 40), (160, 110, 80), (240, 190, 70), (50, 90, 80)),
    ((150, 70, 40), (224, 172, 130), (120, 180, 110), (90, 70, 60)),
    ((200, 200, 210), (236, 196, 160), (150, 100, 180), (50, 50, 70)),
    ((40, 30, 30), (120, 84, 60), (236, 236, 228), (40, 60, 100)),
    ((230, 120, 60), (246, 214, 180), (60, 160, 160), (80, 80, 100)),
    ((90, 60, 110), (210, 160, 120), (230, 130, 160), (60, 60, 70)),
]

CUP = ["oooooo", "offffo", "owwwwo", "owwwwo", ".owwo.", ".owwo.", ".oooo."]
SHOT = ["o...o", "offfo", "offfo", "offfo", "offfo", ".ooo."]
DRINK = ["........", ".oooooo.", ".oTTTTo.", ".oTTTToo", ".oBBBBoo", ".oBBBBo.", "..oooo..", "........"]

BODY = {"COFFEE": ((74, 80, 98), (126, 134, 156)), "WATER": ((78, 120, 160), (134, 174, 208)),
        "MILK": ((222, 222, 212), (250, 250, 244)), "FOAM": ((214, 188, 132), (242, 222, 172))}


def _box(surf, x, y, w, h, fill, edge=PAL["ink"]):
    surf.fill(edge, (x, y, w, h))
    surf.fill(fill, (x + 1, y + 1, w - 2, h - 2))


def _dots(surf, color, points):
    for p in points:
        surf.set_at(p, color)


def dispenser(kind):
    """30 x 26 machine. The cup sits at (12, 15); the progress bar is drawn over the stripe at (4, 5)."""
    s = pygame.Surface((30, 26), pygame.SRCALPHA)
    body, light = BODY[kind]
    _box(s, 1, 1, 28, 25, body)
    s.fill(light, (2, 2, 26, 1))
    s.fill(shade(body, 0.8), (27, 3, 1, 22))
    _box(s, 3, 4, 24, 5, INGREDIENT[kind])
    _box(s, 8, 10, 14, 15, (30, 28, 44))
    s.fill(PAL["steel_light"], (13, 11, 4, 2))
    s.fill((70, 66, 92), (9, 22, 12, 2))
    if kind == "COFFEE":
        _dots(s, PAL["red"], [(4, 12), (5, 12)])
        s.fill(PAL["steel_light"], (3, 15, 3, 3))
        s.fill(PAL["steel_light"], (24, 15, 3, 3))
        _dots(s, PAL["ink"], [(4, 16), (25, 16)])
    elif kind == "WATER":
        _dots(s, (190, 225, 250), [(5, 12), (4, 13), (5, 13), (6, 13), (4, 14), (5, 14), (6, 14), (5, 15)])
        _dots(s, (190, 225, 250), [(24, 16), (23, 17), (24, 17), (25, 17), (24, 18)])
    elif kind == "MILK":
        _dots(s, (70, 70, 80), [(3, 12), (4, 12), (4, 13), (5, 13), (4, 18), (5, 18), (5, 19),
                                (24, 13), (25, 13), (25, 14), (23, 19), (24, 19), (24, 20)])
    elif kind == "FOAM":
        s.fill(PAL["steel_light"], (25, 11, 1, 9))
        _dots(s, PAL["steel_light"], [(24, 19)])
        _dots(s, PAL["white"], [(4, 13), (5, 12), (5, 14), (6, 13), (4, 17), (5, 18)])
    return s


def cup_tower():
    s = pygame.Surface((30, 26), pygame.SRCALPHA)
    _box(s, 7, 1, 16, 25, PAL["steel"])
    s.fill(PAL["steel_light"], (8, 2, 1, 23))
    for i in range(5):
        y = 3 + i * 4
        s.fill(PAL["white"], (10, y, 10, 3))
        s.fill(PAL["grey"], (10, y + 2, 10, 1))
    s.fill(PAL["ink"], (9, 23, 12, 1))
    return s


def pickup_board():
    s = pygame.Surface((30, 26), pygame.SRCALPHA)
    _box(s, 1, 2, 28, 21, (44, 72, 60), PAL["wood_dark"])
    pygame.draw.rect(s, PAL["wood"], (2, 3, 26, 19), 1)
    chalk = (226, 232, 220)
    pygame.draw.rect(s, chalk, (7, 9, 8, 8), 1)                      # cup
    _dots(s, chalk, [(15, 11), (16, 11), (16, 12), (16, 13), (15, 13), (9, 6), (10, 7), (12, 6), (13, 7)])
    s.fill(chalk, (22, 7, 1, 8))                                     # arrow down to the counter
    _dots(s, chalk, [(20, 13), (21, 14), (23, 14), (24, 13), (22, 15), (21, 15), (23, 15), (22, 16)])
    return s


class Art:
    def __init__(self):
        self.robot = [sprite(ROBOT + legs, ROBOT_COLORS) for legs in ROBOT_LEGS]
        self.robot_flip = [pygame.transform.flip(img, True, False) for img in self.robot]
        self.customers = []
        for hair, skin, shirt, trousers in LOOKS:
            colors = {"o": PAL["ink"], "h": hair, "s": skin, "e": PAL["ink"], "t": shirt,
                      "T": shade(shirt, 0.78), "p": trousers, "b": (40, 36, 48)}
            self.customers.append(sprite(CUSTOMER, colors))
        self.machine = {name: dispenser(name) for name in BODY}
        self.machine["CUPS"] = cup_tower()
        self.machine["PICKUP"] = pickup_board()
        self.shot = sprite(SHOT, {"o": (200, 210, 220), "f": PAL["coffee"]})
        self.drink_icon = {}
        for drink, recipe in RECIPES.items():
            top = PAL["crema"] if len(recipe) == 1 else INGREDIENT[recipe[-1]]
            self.drink_icon[drink] = sprite(DRINK, {"o": PAL["ink"], "T": top, "B": PAL["coffee"]})
        self._cups = {}

    def cup(self, content=None):
        """Paper cup; content is the colour of what is inside (None = empty)."""
        if content not in self._cups:
            fill = content if content is not None else (64, 62, 78)
            self._cups[content] = sprite(CUP, {"o": PAL["ink"], "w": PAL["white"], "f": fill})
        return self._cups[content]

    def icon(self):
        surf = pygame.Surface((40, 40), pygame.SRCALPHA)
        surf.blit(pygame.transform.scale(self.robot[0], (28, 40)), (6, 0))
        return surf

    def background(self, stations=None, shelf_x=None):
        """Static scene. `stations` = [(name, x)], names like "COFFEE2" use the sprite of their kind."""
        stations = L.STATIONS if stations is None else stations
        shelf_x = L.SHELF_X if shelf_x is None else shelf_x
        pickup_x = dict(stations)["PICKUP"]
        bg = pygame.Surface((L.W, L.H))
        bg.fill(PAL["panel"])

        # back wall
        bg.fill(PAL["wall"], (0, L.WALL_Y, L.W, L.LANE_Y - L.WALL_Y))
        for i, y in enumerate(range(L.WALL_Y + 7, L.LANE_Y - 2, 7)):
            bg.fill(PAL["wall_dark"], (0, y, L.W, 1))
            for x in range(8 if i % 2 else 0, L.W, 16):
                bg.fill(PAL["wall_dark"], (x, y - 6, 1, 6))
        bg.fill(PAL["wall_light"], (0, L.WALL_Y, L.W, 1))
        bg.fill(PAL["wall_dark"], (0, L.LANE_Y - 2, L.W, 2))

        # wooden floor behind the counter
        for i, x in enumerate(range(0, L.W, 16)):
            bg.fill(PAL["floor_a"] if i % 2 == 0 else PAL["floor_b"], (x, L.LANE_Y, 16, L.COUNTER_Y - L.LANE_Y))
            bg.fill(shade(PAL["floor_b"], 0.86), (x, L.LANE_Y, 1, L.COUNTER_Y - L.LANE_Y))
        for name, x in stations:
            bg.fill(PAL["floor_mat"], (x - 13, L.LANE_Y + 1, 26, 2))
            bg.blit(self.machine[name.rstrip("0123456789")], (x - 15, L.MACH_Y))

        # shelf for pre-pulled shots
        bg.fill(PAL["wood"], (shelf_x - 11, L.SHELF_Y, 22, 2))
        bg.fill(PAL["wood_dark"], (shelf_x - 11, L.SHELF_Y + 2, 1, 3))
        bg.fill(PAL["wood_dark"], (shelf_x + 10, L.SHELF_Y + 2, 1, 3))

        # counter
        bg.fill(PAL["wood_light"], (0, L.COUNTER_Y, L.W, 4))
        bg.fill(PAL["wood"], (0, L.COUNTER_Y + 4, L.W, 6))
        bg.fill(PAL["wood_dark"], (0, L.COUNTER_Y + 10, L.W, 1))
        for x in range(12, L.W, 24):
            bg.fill(PAL["wood_dark"], (x, L.COUNTER_Y + 5, 1, 5))
        px = pickup_x
        bg.fill(shade(PAL["green"], 0.7), (px - 14, L.COUNTER_Y, 28, 4))
        bg.fill(PAL["green"], (px - 13, L.COUNTER_Y + 1, 26, 2))

        # tiled floor for the customers
        for iy, y in enumerate(range(L.CUST_Y, L.HINT_Y, 11)):
            for ix, x in enumerate(range(0, L.W, 12)):
                bg.fill(PAL["tile_a"] if (ix + iy) % 2 == 0 else PAL["tile_b"], (x, y, 12, min(11, L.HINT_Y - y)))
        bg.fill((120, 60, 60), (0, L.CUST_Y + 14, 6, 26))   # door mat: customers enter on the left
        return bg
