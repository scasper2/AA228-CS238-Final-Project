"""A 5x7 pixel font drawn from data, so the game needs no font files."""
import pygame

# Classic 5x7 LCD glyphs for ASCII 32..122: five column bytes per character, bit 0 = top row.
_ASCII = (
    "0000000000" "00005F0000" "0007000700" "147F147F14" "242A7F2A12" "2313086462" "3649552250" "0005030000"
    "001C224100" "0041221C00" "082A1C2A08" "08083E0808" "0050300000" "0808080808" "0060600000" "2010080402"
    "3E5149453E" "00427F4000" "4261514946" "2141454B31" "1814127F10" "2745454539" "3C4A494930" "0171090503"
    "3649494936" "064949291E" "0036360000" "0056360000" "0008142241" "1414141414" "4122140800" "0201510906"
    "324979413E" "7E1111117E" "7F49494936" "3E41414122" "7F4141221C" "7F49494941" "7F09090101" "3E41415132"
    "7F0808087F" "00417F4100" "2040413F01" "7F08142241" "7F40404040" "7F0204027F" "7F0408107F" "3E4141413E"
    "7F09090906" "3E4151215E" "7F09192946" "4649494931" "01017F0101" "3F4040403F" "1F2040201F" "7F2018207F"
    "6314081463" "0304780403" "6151494543" "00007F4141" "0204081020" "41417F0000" "0402010204" "4040404040"
    "0001020400" "2054545478" "7F48444438" "3844444420" "384444487F" "3854545418" "087E090102" "081454543C"
    "7F08040478" "00447D4000" "2040443D00" "007F102844" "00417F4000" "7C04180478" "7C08040478" "3844444438"
    "7C14141408" "081414187C" "7C08040408" "4854545420" "043F444020" "3C4040207C" "1C2040201C" "3C4030403C"
    "4428102844" "0C5050503C" "4464544C44"
)

_EXTRA = {  # symbols, seven rows each
    "▶": ["#....", "##...", "###..", "####.", "###..", "##...", "#...."],
    "◀": ["....#", "...##", "..###", ".####", "..###", "...##", "....#"],
    "▼": [".....", "#####", "#####", ".###.", ".###.", "..#..", "....."],
    "▲": [".....", "..#..", ".###.", ".###.", "#####", "#####", "....."],
    "✓": [".....", "....#", "...##", "#.##.", "###..", ".#...", "....."],
    "♥": [".....", ".#.#.", "#####", "#####", ".###.", "..#..", "....."],
    "⌛": ["#####", "#...#", ".#.#.", "..#..", ".#.#.", "#...#", "#####"],
    "‖": ["##.##"] * 7,
    "·": [".", ".", ".", "#", ".", ".", "."],
}


class PixelFont:
    HEIGHT = 7

    def __init__(self):
        self.cols = {}
        for i in range(len(_ASCII) // 10):
            chunk = _ASCII[i * 10:(i + 1) * 10]
            cols = [int(chunk[j:j + 2], 16) for j in range(0, 10, 2)]
            ch = chr(32 + i)
            if ch == " ":
                cols = [0, 0, 0]
            elif not ch.isdigit():  # digits keep their full width so numbers do not jitter
                while cols[0] == 0:
                    cols.pop(0)
                while cols[-1] == 0:
                    cols.pop()
            self.cols[ch] = cols
        for ch, rows in _EXTRA.items():
            self.cols[ch] = [sum(1 << y for y in range(7) if rows[y][x] == "#") for x in range(len(rows[0]))]
        self._cache = {}

    def _glyph(self, ch):
        return self.cols.get(ch) or self.cols["?"]

    def width(self, text, scale=1):
        return max(0, sum(len(self._glyph(ch)) + 1 for ch in text) - 1) * scale

    def render(self, text, color, scale=1):
        key = (text, tuple(color), scale)
        surf = self._cache.get(key)
        if surf is None:
            w = max(1, self.width(text))
            surf = pygame.Surface((w, self.HEIGHT), pygame.SRCALPHA)
            x = 0
            for ch in text:
                cols = self._glyph(ch)
                for cx, bits in enumerate(cols):
                    for y in range(self.HEIGHT):
                        if bits >> y & 1:
                            surf.set_at((x + cx, y), color)
                x += len(cols) + 1
            if scale != 1:
                surf = pygame.transform.scale(surf, (w * scale, self.HEIGHT * scale))
            if len(self._cache) > 4000:
                self._cache.clear()
            self._cache[key] = surf
        return surf

    def draw(self, target, text, pos, color, scale=1, align="left", shadow=None):
        """Blit text; pos is the top-left, top-centre or top-right corner. Returns the text width."""
        text = str(text)
        w = self.width(text, scale)
        x, y = pos
        if align == "center":
            x -= w // 2
        elif align == "right":
            x -= w
        if shadow is not None:
            target.blit(self.render(text, shadow, scale), (x + scale, y + scale))
        target.blit(self.render(text, color, scale), (x, y))
        return w
