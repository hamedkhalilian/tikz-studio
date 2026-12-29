"""Do two renderings show the same picture? Standard library only.

    compare(original, candidate) -> Diff(verdict, score, detail, hint)

What makes this hard: rounding positions to 1 mm moves things by up to 2 px
*against each other*, at 100 dpi, where a letter is 6 px high. A comparison
that tolerates 3 px everywhere cannot tell r from s; one that does not rejects
every rounded picture. So the tolerance is local and rigid (_unexplained): a
piece of ink may move by REACH, but the whole 9 x 9 window around it must then
fit, blank pixels included. On top of that come finer tests for words
(_changed_words), for flat colours (_fill_differences) and for the strength of
the ink, pale or not (_faint_differences), and a short list of effects that
rounding does have (_forgive).

Verdicts
  matched      nothing is left unexplained. The score is then exactly 0.
  approximate  something is, but nothing is far from ink of the other picture:
               another letter, arrowhead, dash pattern, or a colour. It may be
               cosmetic (a different arrow tip) or not (a different letter);
               pixels cannot tell which, so treat it as "ask the user".
  different    a part is missing, extra or elsewhere: at least COARSE pixels of
               ink have no ink at all within 6 px in the other picture, or a
               quarter of all contours is unexplained, or the size is off by a
               fifth. A strong change of a fill can also end up here.

Measured (poppler 24.02, 100 dpi)
  * The corpus in tests/test_oracle.py: 4 ordinary pictures, 24 variants that
    must match and 50 that must not: all right. Closest call: matched pictures
    have 0 unexplained pixels, the least wrong picture (one letter of an edge
    label) has 19. The limit is 1; TINY = 3 pixels per place are forgiven.
  * 16 random pictures that no constant was tuned on (crowded, labels lying
    across lines, white text on dark fills): 538 of 548 wrong variants found.
    Rounded ones accepted: only 30 of 48. Identical or translated: 32 of 32.
    So the verdict errs towards "approximate", but it is not a proof.
  * 30 random pictures with pale parts, likewise not tuned on: 376 of 407
    losses found (without _faint_differences: 235), 33 of 90 rounded ones
    rejected (31). The losses: pale grid, box, line, arrow, text; opacity 0.4;
    dotted for dashed or solid; corners.

Known errors
  * Accepted although wrong, kinds that a picture of 100 dpi hardly shows:
    dash dot or densely dashed for dashed, dotted for a short dashed edge, another
    corner radius, one letter turned by a few degrees, opacity above about 0.45
    on a thin line, a line 1.5 times as thick. The importer does not rely on the
    oracle for these: TeX itself reports them (importer._paint_notes).
  * Accepted although wrong (all 10 misses above are of these kinds): letters
    that differ in a few pixels (t and l, e and o, 5 and 6, x and z, a subscript
    i and j), not always but sometimes; a missing border on a dark fill; an
    arrowhead hidden under other ink. Also a changed label that lies across a
    line, dashed instead of solid on an edge of a few mm, and a line that is one
    pixel (0.7 pt) thicker.
  * Rejected (as "approximate") although only rounded: pictures where a label
    or an arrow tip touches a third thing, e.g. an arrow into the very corner of
    a filled box, or a label close to a dashed line.
  * The constants hold for 100 dpi and for text of about 10 pt.
"""
from __future__ import annotations

import re
from collections import Counter
from copy import copy
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import accumulate

from .render import Image

# All lengths are pixels at 100 dpi (1 mm = 3.94 px), the resolution at which
# the constants below were calibrated. Compare at that resolution.
REACH = 5               # two rounded things drift apart by at most ~1.2 mm
LABEL_REACH = 14        # `node[auto]` flips its anchor: the label jumps
STRICT = (9, 2)         # window side; how deep inside it a pixel must lie
LENIENT = (5, 1)
PAD = STRICT[0] + REACH + 2         # what a window can see around a piece
LEVELS = ((140, 20), (180, 70))     # ink >= first here needs ink >= second there.
                        # Not below 128: poppler draws the same 0.8 pt border
                        # 1 or 2 px thick, depending on where it falls
TEXT_LEVELS = ((100, 20), (170, 70))
GAP = 6                 # between two words of a label
SOLID = 100             # ink that separates letters from the paper
BLURRED = (44, 12)      # the same for a slightly blurred picture: a slanted thin
                        # line has pixels as faint as the gaps of a dashed one
FILL_STEP = 8           # difference of a flat colour that counts, of 255
TILE = 40
HOPELESS = 150          # that many of them: no closer look, the pictures differ
MARGIN = 24             # white border of the common canvas
TINY = 3                # unexplained pixels that may be noise
COARSE = 15             # pixels of ink with nothing near them = a missing part


@dataclass(frozen=True)
class Diff:
    verdict: str        # "matched" | "approximate" | "different"
    score: float        # 0 = identical ... 1 = nothing in common
    detail: dict = field(repr=False)
    hint: str = ""


def compare(original: Image, candidate: Image) -> Diff:
    a, b = _crop(original), _crop(candidate)
    if not a or not b:
        if a or b:
            return Diff("different", 1.0, {"blank": True},
                        "The candidate is blank." if a else
                        "The original is blank, but the candidate draws something.")
        return Diff("matched", 0.0, {"blank": True}, "")
    if a == b:
        return Diff("matched", 0.0, {"identical": True}, "")
    c = _Canvas(a, b)
    missing, extra, coarse, checked = _ink_differences(c)
    recoloured, colours = _fill_differences(c)
    # Outlines, not areas: one large filled box must not make the rest look small.
    ink = max(1.0, sum(_count(_not_flat(p, c.width, c.width * c.height)) for p in c.planes) / 3)
    grown = max(abs(b[0] - a[0]) / max(a[0], 40), abs(b[1] - a[1]) / max(a[1], 40))
    faint = [(), ()]
    if coarse >= COARSE or (len(missing) + len(extra)) / ink >= 0.25 or grown > 0.2:
        verdict = "different"
    else:
        faint = _faint_differences(c)       # uses c.moved, which _ink_differences fills
        missing, extra = (sorted({*pts, *more}) for pts, more in zip((missing, extra), faint))
        verdict = "approximate" if missing or extra or recoloured else "matched"
    score = min(1.0, (len(missing) + len(extra) + 2 * len(recoloured)) / ink)
    detail = {"missing_px": len(missing), "extra_px": len(extra), "coarse_px": coarse,
              "faint_px": len(faint[0]) + len(faint[1]), "recoloured_px": len(recoloured), "ink_px": round(ink), "refined": checked,
              "size": [list(a[:2]), list(b[:2])]}
    hint = "" if verdict == "matched" else _hint(c, a, b, missing, extra, recoloured, colours, grown)
    return Diff(verdict, round(score, 4) or (0.0 if verdict == "matched" else 0.0001), detail, hint)


def overlay(original: Image, candidate: Image) -> Image:
    """Grey: in both. Reddish: only in the original. Bluish: only in the candidate."""
    a, b = (_crop(i) or (1, 1, b"\xff" * 3) for i in (original, candidate))
    c = _Canvas(a, b)
    a, b = (planes[0] if len(planes) == 1 else bytes(map(min, *planes)) for planes in c.planes)
    pale = bytes(255 - (255 - v) // 2 for v in range(256))
    out = bytearray(3 * len(a))
    out[0::3] = b.translate(pale)
    out[1::3] = bytes(255 - (255 - min(p, q)) // 2 - abs(p - q) // 3 for p, q in zip(a, b))
    out[2::3] = a.translate(pale)
    return Image(c.width, c.height, bytes(out))


# ---------------------------------------------------------------------- canvas
def _crop(im: Image):
    """(width, height, data) of the inked part, or None if blank."""
    stride, data = 3 * im.width, im.data
    limit = 255 - FAINT
    rows = [y for y in range(im.height) if min(data[y * stride:(y + 1) * stride]) <= limit]
    if not rows:
        return None
    top, bottom = rows[0], rows[-1] + 1
    data = data[top * stride:bottom * stride]
    inked = [x for x in range(im.width) if min(min(data[3 * x + k::stride]) for k in (0, 1, 2)) <= limit]
    left, right = inked[0], inked[-1] + 1
    return (right - left, bottom - top,
            b"".join(data[y + 3 * left:y + 3 * right] for y in range(0, len(data), stride)))


class _Canvas:
    """Both pictures, aligned, on white canvases of the same size.

    .planes[i]  the distinct colour channels of picture i, as bytes
    .strong[i], .weak[i]  bitmaps: some channel has much / any ink

    A bitmap is ONE integer, a bit per pixel, row-major, first pixel in the
    highest bit. Shifting it moves the whole picture, and AND/OR work on a
    million pixels in microseconds: this is what makes pure Python fast enough."""

    def __init__(self, a, b):
        dx, dy = _align(a, b)
        x0, y0 = min(0, dx), min(0, dy)
        self.origin = (MARGIN - x0, MARGIN - y0)        # of the original
        self.width, self.height = (         # never smaller than one tile
            max(max(a[k], b[k] + d) - low + 2 * MARGIN, TILE + 2 * PAD)
            for k, d, low in ((0, dx, x0), (1, dy, y0)))
        grey = all(p[2][0::3] == p[2][1::3] == p[2][2::3] for p in (a, b))
        self.planes = [[self._paste(p, k, x, y) for k in ((0,) if grey else (0, 1, 2))]
                       for p, x, y in ((a, -x0, -y0), (b, dx - x0, dy - y0))]
        self.strong = [_any(_bits(p, LEVELS[0][0]) | _bits(_blur(p, self.width), BLURRED[0]) for p in ps)
                       for ps in self.planes]
        self.weak = [_any(_bits(p, LEVELS[0][1]) for p in ps) for ps in self.planes]
        # [(paper colour, (words here, words there))]: writing is what stands
        # out from a flat colour, be it white, a fill, or a dark fill
        self.moved = [set(), set()]     # labels that jumped, found by _forgive_moved_labels
        self.words = [(paper, [_words(_any(int(p.translate(_unlike(v, 70)), 2) for p, v in zip(ps, paper)),
                                      self.width, self.height) for ps in self.planes])
                      for paper in self._flat_colours()]

    def _flat_colours(self) -> list:
        found, n = Counter(), self.width * self.height
        for ps in self.planes:
            flat = bin(~_not_flat(ps, self.width, n) & (1 << n) - 1)[2:].zfill(n)
            found.update(zip(flat[::7], *(p[::7] for p in ps)))
        return [key[1:] for key, count in found.most_common(12) if key[0] == "1" and count >= 9][:8]

    def _paste(self, picture, channel, x, y):
        w, h, data = picture
        plane = data[channel::3]
        left = b"\xff" * (MARGIN + x)
        right = b"\xff" * (self.width - w - len(left))
        above = b"\xff" * (self.width * (MARGIN + y))
        body = b"".join(left + plane[k:k + w] + right for k in range(0, w * h, w))
        return (above + body).ljust(self.width * self.height, b"\xff")

    def tile(self, x, y, side):
        """The same planes, cut to a square."""
        return [[b"".join(p[r * self.width + x:r * self.width + x + side] for r in range(y, y + side))
                 for p in ps] for ps in self.planes]


def _align(a, b) -> tuple:
    """Where to put b on a: the offset with most common ink, tried from the
    corners and centres of the two boxes and then refined. At least one of
    these is right even if a part at the rim is missing or has moved."""
    w, h = max(a[0], b[0]) + 2 * MARGIN, max(a[1], b[1]) + 2 * MARGIN
    maps = []
    for pw, ph, data in (a, b):
        plane = bytes(map(min, data[0::3], data[1::3], data[2::3]))
        left, right = b"\xff" * MARGIN, b"\xff" * (w - pw - MARGIN)
        plane = (b"\xff" * (w * MARGIN) + b"".join(
            left + plane[k:k + pw] + right for k in range(0, pw * ph, pw))).ljust(w * h, b"\xff")
        maps.append((_bits(plane, LEVELS[0][0]), _bits(plane, LEVELS[0][1])))
    (strong_a, weak_a), (strong_b, weak_b) = maps

    def common(dx, dy):
        n = -dx - dy * w
        return (_count(_move(strong_b, n) & weak_a) + _count(strong_a & _move(weak_b, n)),
                -abs(dx) - abs(dy), dx, dy)
    dw, dh = a[0] - b[0], a[1] - b[1]
    best = max(common(x, y) for x in {0, dw // 2, dw} for y in {0, dh // 2, dh})
    for step in (2, 1, 1):
        best = max(common(best[2] + i * step, best[3] + j * step)
                   for i in (-1, 0, 1) for j in (-1, 0, 1))
    return best[2:]


# --------------------------------------------------------------------- bitmaps
if hasattr(int, "bit_count"):               # Python >= 3.10
    _count = int.bit_count
else:
    def _count(bits):
        return bin(bits).count("1")


@lru_cache(maxsize=None)
def _ink(level: int) -> bytes:
    return bytes(49 if 255 - v >= level else 48 for v in range(256))        # "1", "0"


def _bits(plane: bytes, level: int) -> int:
    return int(plane.translate(_ink(level)), 2)


@lru_cache(maxsize=None)
def _unlike(value: int, step: int) -> bytes:
    return bytes(49 if abs(v - value) >= step else 48 for v in range(256))


@lru_cache(maxsize=None)
def _off(fill: int, share: float) -> bytes:
    """Like _ink, for what stands out from a fill: at least this share of the
    way from its ink to black."""
    return bytes(49 if 255 - v > fill + share * (255 - fill) else 48 for v in range(256))


def _uneven(plane: bytes, steps) -> int:
    """Bytewise non-zero where a pixel differs from one `step` further back."""
    p, out = int.from_bytes(plane, "big"), 0
    for step in steps:
        out |= p ^ (p >> 8 * step)
    return out


def _fills(planes, width: int) -> list:
    """Ink of the areas (not lines) of constant pale colour. (On dark ones a
    border has too little contrast for any test; for writing see _changed_words.)"""
    found = Counter()
    for plane in planes:
        if min(plane) < 255:
            mask = _uneven(plane, (1, 2, width, 2 * width)).to_bytes(len(plane), "big")
            mask = mask.translate(b"\0" + b"\xff" * 255)
            flat = int.from_bytes(plane, "big") | int.from_bytes(mask, "big")
            found.update(flat.to_bytes(len(plane), "big")[::3])
    return [255 - v for v, n in found.most_common(6) if 145 <= v <= 240 and n >= 14]


def _bitmaps(plane: bytes, fills: list, width: int, levels) -> list:
    """[(what must be explained, what explains it)].

    LEVELS suit ink on white. On a fill everything has "any ink", so any letter
    would match any other; hence one more pair per fill: whatever stands out
    from it is not explained by the bare fill. Bare means equal neighbours on
    both sides (when blurred: all four), lest a pixel at some edge that happens
    to have that value counts."""
    blurred = _blur(plane, width)
    out = [(_bits(plane, hi), _bits(plane, lo)) for hi, lo in levels]
    out.append(tuple(_bits(blurred, level) for level in BLURRED))
    if fills:
        n = len(plane)
        across, down = (int(_uneven(plane, (step,)).to_bytes(n, "big")
                            .translate(b"0" + b"1" * 255), 2) for step in (1, width))
        across, down = across | across << 1, down | down << width
        out += [(int(p.translate(_off(f, much)), 2),
                 int(p.translate(_off(f, any_)), 2)
                 | (across | down if p is blurred else across & down))
                for f in fills for p, much, any_ in ((plane, 0.55, 0.02), (blurred, 0.2, 0.04))]
    return out


def _any(bitmaps) -> int:
    out = 0
    for b in bitmaps:
        out |= b
    return out


def _move(bits: int, n: int) -> int:
    return bits << n if n >= 0 else bits >> -n


def _spread(bits: int, side: int, step: int) -> int:
    """OR of `side` copies, each moved by one more step (in log2 many ORs)."""
    done = 1
    while done < side:
        s = min(done, side - done)
        bits |= bits << (s * step)
        done += s
    return bits


def _core(bits: int, step: int) -> int:
    """The last pixel of every full 3 x 3 square."""
    bits &= bits >> 1 & bits >> 2
    return bits & bits >> step & bits >> 2 * step


def _points(bits: int, width: int, height: int, x0: int = 0, y0: int = 0) -> list:
    s, out = bin(bits)[2:].zfill(width * height), []
    i = s.find("1")
    while i >= 0:
        out.append((i // width + y0, i % width + x0))
        i = s.find("1", i + 1)
    return out


# ------------------------------------------------------------------------- ink
_SHIFTS = sorted(((x, y) for x in range(-REACH, REACH + 1) for y in range(-REACH, REACH + 1)),
                 key=lambda s: s[0] ** 2 + s[1] ** 2)


def _unexplained(left, right, todo, width, height, window, pairs=None, levels=LEVELS, reach=REACH):
    """The heart of the matter. A pixel of `todo` (one bitmap per picture) is
    explained if for some shift of at most `reach` the two pictures agree on a
    whole window around it: no ink here without ink there, nor vice versa.

    So parts may drift apart by a millimetre, but inside a window (about the
    size of a letter) everything must fit rigidly, blank pixels included."""
    side, depth = window
    inner = side - 2 * depth
    full = (1 << (width * height)) - 1
    ua, ub = todo
    if not ua | ub:
        return 0, 0
    distinct = dict.fromkeys(zip(left, right))      # black ink: all channels are equal
    channels = [list(zip(left, right)).index(pair) for pair in distinct]
    fills = [_fills(pair, width) if levels is LEVELS else [] for pair in distinct]
    for some in (pairs or [(left, right)]):
        a, b = ([m for k, f in zip(channels, fills) for m in _bitmaps(planes[k], f, width, levels)]
                for planes in some)
        for dx, dy in _SHIFTS:
            if max(abs(dx), abs(dy)) > reach:
                continue
            n = -dx - dy * width
            clash = 0
            for (strong_a, weak_a), (strong_b, weak_b) in zip(a, b):
                there = _move(weak_b, n)
                clash |= (strong_a | there) ^ there                 # a & ~b
                clash |= (_move(strong_b, n) | weak_a) ^ weak_a
            blocked = _spread(_spread(clash, side, 1), side, width) & full
            good = _spread(_spread(full ^ blocked, inner, 1), inner, width)
            good >>= (side - 1 - depth) * (1 + width)               # recentre
            ua = (ua | good) ^ good
            good = _move(good, -n)
            ub = (ub | good) ^ good
            if not ua | ub:
                return 0, 0
    return ua, ub


def _half(plane: bytes, step: int) -> bytes:
    """The mean of each pixel and the one `step` further on."""
    n = len(plane)
    p, q = int.from_bytes(plane, "big"), int.from_bytes(plane[step:] + b"\xff" * step, "big")
    # a + b = 2 (a & b) + (a ^ b), halved bytewise without carries
    return ((p & q) + (((p ^ q) >> 1) & int.from_bytes(b"\x7f" * n, "big"))).to_bytes(n, "big")


def _blur(plane: bytes, width: int) -> bytes:
    """Weights 1-2-1 in both directions."""
    for step in (1, 1, width, width):
        plane = _half(plane, step)
    return b"\xff" * (1 + width) + plane[:-1 - width]        # recentre


def _half_pixel_pairs(planes, width):
    """Anti-aliasing depends on where a line falls between two pixels. So also
    compare with either picture moved by half a pixel, right or down."""
    a, b = planes
    return [([_half(p, s) for p in a], b) for s in (1, width)] + \
           [(a, [_half(p, s) for p in b]) for s in (1, width)]


def _ink_differences(c):
    """(missing pixels, extra pixels, size of the worst part without any
    counterpart, whether the fine tests were made)"""
    w, h = c.width, c.height
    changed = _changed_words(c)
    ua, ub = _unexplained(*c.planes, c.strong, w, h, STRICT)
    if not ua | ub:
        return changed[0], changed[1], 0, True
    left, tiles = _by_tile((ua, ub), w, h)
    coarse = _far_from_ink(c, left)
    refined = coarse < HOPELESS
    if refined:
        fine, loose = ([], []), (set(), set())
        for (tx, ty), core in tiles.items():
            strict, lenient = _second_look(c, tx * TILE, ty * TILE, core)
            for k in (0, 1):
                fine[k].extend(strict[k])
                loose[k].update(lenient[k])
        left = _forgive(c, fine, loose)
        coarse = _far_from_ink(c, left)
    left = [sorted({*pts, *more}) for pts, more in zip(left, changed)]
    return left[0], left[1], coarse, refined


def _far_from_ink(c, left) -> int:
    """How much of `left`, at its worst place, has no ink at all within 6 px in
    the other picture?"""
    worst, w = 0, c.width
    for pts, other in zip(left, reversed(c.weak)):
        near = _spread(_spread(other, 13, 1), 13, w) >> 6 * (1 + w)
        near = bin(near)[2:].zfill(w * c.height)
        worst = max(worst, _worst([p for p in pts if near[p[0] * w + p[1]] == "0"], 80))
    return worst


def _by_tile(bitmaps, w, h) -> tuple:
    left, tiles = [_points(u, w, h) for u in bitmaps], {}
    for k, pts in enumerate(left):
        for y, x in pts:
            tiles.setdefault((x // TILE, y // TILE), ([], []))[k].append((y, x))
    return left, tiles


def _second_look(c, x, y, core):
    """Both tests with half-pixel shifts, on one tile and its surroundings."""
    side = TILE + 2 * PAD
    x, y = min(max(0, x - PAD), c.width - side), min(max(0, y - PAD), c.height - side)
    planes = c.tile(x, y, side)
    todo = [sum(1 << (side * side - 1 - (py - y) * side - (px - x)) for py, px in pts) for pts in core]
    halves = _half_pixel_pairs(planes, side)
    strict = _unexplained(*planes, todo, side, side, STRICT, halves)
    lenient = _unexplained(*planes, strict, side, side, LENIENT, [tuple(planes)] + halves)
    return [[_points(u, side, side, x, y) for u in us] for us in (strict, lenient)]


def _forgive(c, fine, loose):
    """Drop unexplained pixels that rounding does produce:

      * tiny specks;
      * labels that reappear unchanged a few mm away (`auto` flips the anchor);
      * junctions, where a line, an arrow tip and a border meet and each has
        moved a little differently, so that no window fits. The marks of a
        junction: small, not in a word, about as much ink on both sides, and
        the smaller LENIENT window does fit. A lost or turned arrowhead fails
        the last two."""
    fine = _forgive_moved_labels(c, fine)
    texts = [[box for _, words in c.words for box in words[k]] for k in (0, 1)]
    sides = [set(p) for p in fine]
    keep = ([], [])
    for cluster in _clusters(sides[0] | sides[1], 3):
        parts = [cluster & s for s in sides]
        na, nb = map(len, parts)
        if na + nb <= TINY:
            continue
        if (_extent(cluster) <= 11 and abs(na - nb) <= max(6, 0.25 * (na + nb))
                and all(len(p & l) <= max(4, 0.25 * len(p)) for p, l in zip(parts, loose))
                and not any(x0 <= x < x1 and y0 <= y < y1 for part, boxes in zip(parts, texts)
                            for y, x in part for x0, y0, x1, y1, _ in boxes)):
            continue
        for k in (0, 1):
            keep[k].extend(parts[k])
    return keep


def _flood(seed, inside, w, max_w, max_h, rx, ry):
    """The connected part of the pixels `inside` around `seed`, or None if it is larger
    than the box. Gaps of rx - 1, ry - 1 pixels are bridged."""
    seen, stack = set(seed), list(seed)
    ys, xs = [y for y, _ in seed], [x for _, x in seed]
    top, bottom, left, right = min(ys), max(ys), min(xs), max(xs)
    while stack:
        y, x = stack.pop()
        for q in ((y + j, x + i) for j in range(-ry, ry + 1) for i in range(-rx, rx + 1)):
            if q not in seen and inside(q[0] * w + q[1]):
                seen.add(q)
                stack.append(q)
                top, bottom = min(top, q[0]), max(bottom, q[0])
                left, right = min(left, q[1]), max(right, q[1])
        if right - left > max_w or bottom - top > max_h:
            return None
    return seen


def _forgive_moved_labels(c, fine):
    w = c.width
    n = w * c.height
    # not c.strong, whose blurred part closes the gap between a label and its edge
    ink = [bytes(map(int, bin(_any(_bits(p, SOLID) for p in ps))[2:].zfill(n)))
           for ps in c.planes]
    moves = []
    for reach in ((5, 3), (4, 3), (3, 2), (2, 2)):  # whole words if the surroundings allow
        blobs = []
        for pts, bitmap in zip(fine, ink):
            found = []
            for cluster in _clusters(set(pts), 2):
                if not any(cluster & f for f in found):
                    blob = _flood(cluster, bitmap.__getitem__, w, 90, 18, *reach)
                    if blob:                # drop faint seeds: sizes are compared
                        found.append({(y, x) for y, x in blob if bitmap[y * w + x]})
            blobs.append(found)
        for one in blobs[0]:
            for two in blobs[1]:
                shift = len(one) >= 6 and _same_label(c, one, two)
                # Neighbours that part are not one label that moved: "a b" -> "b a".
                if shift and all(max(abs(shift[0] - s[0]), abs(shift[1] - s[1])) <= 2
                                 or _distance(one, other) > 25 for other, s in moves):
                    moves.append((one, shift))
                    for moved, blob in zip(c.moved, (one, two)):
                        moved.update(blob)
                    blobs[1].remove(two)
                    fine = [[p for p in pts if p not in halo] for pts, halo in
                            zip(fine, ({(y + j, x + i) for y, x in blob for j in range(-2, 3)
                                        for i in range(-2, 3)} for blob in (one, two)))]
                    break
    return fine


def _distance(one, two) -> int:
    """Between the bounding boxes, along the worse axis."""
    a, b = ([(min(v), max(v)) for v in zip(*blob)] for blob in (one, two))
    return max(max(p[0], q[0]) - min(p[1], q[1]) for p, q in zip(a, b))


def _same_label(c, one, two):
    """The shift that takes one blob to the other, or None. Each blob is cut
    out alone, then the usual window test decides."""
    if abs(len(one) - len(two)) > 0.4 * len(one):
        return None
    boxes = [tuple(map(min, zip(*blob))) + tuple(map(max, zip(*blob))) for blob in (one, two)]
    shift = boxes[1][0] - boxes[0][0], boxes[1][1] - boxes[0][1]
    if not REACH <= max(map(abs, shift)) <= LABEL_REACH:
        return None                         # a smaller shift was tried before
    pad = PAD
    high, wide = (max(b[k + 2] - b[k] for b in boxes) + 2 * pad for k in (0, 1))
    cuts, todo = [], []
    for blob, (top, left, _, _), planes in zip((one, two), boxes, c.planes):
        def at(y, x):
            return (y - top + pad) * wide + x - left + pad
        cut = [bytearray(b"\xff" * (wide * high)) for _ in planes]
        for y, x in {(y + j, x + i) for y, x in blob for j in (-1, 0, 1) for i in (-1, 0, 1)}:
            for plane, piece in zip(planes, cut):
                piece[at(y, x)] = plane[y * c.width + x]
        cuts.append([bytes(piece) for piece in cut])
        todo.append(sum(1 << (wide * high - 1 - at(y, x)) for y, x in blob))
    rest = _unexplained(*cuts, todo, wide, high, STRICT,
                        [tuple(cuts)] + _half_pixel_pairs(cuts, wide))
    return shift if sum(map(_count, rest)) <= TINY else None


def _changed_words(c) -> tuple:
    """Pixels of words that read differently from their counterpart.

    A word is rigid and free of the 1-or-2-pixel jumps of borders, so it is
    held to a finer standard than the rest of the picture: cut out, freed of
    the fill behind it, compared at TEXT_LEVELS within 2 px. This also closes a
    blind spot of the window test: "model" -> "nodel". There the left half fits
    with one shift and the right half with another, and every leg of the m
    finds a leg of the n; but the word has become 2.8 pt = 3.9 px narrower."""
    out = ([], [])
    for paper, words in c.words:
        for one, two in _word_pairs(*words):
            # Its parts may be unchanged: a dash next to a label is no letter.
            if _reads_differently(c, one, two, paper) and not (
                    len(one[4]) == len(two[4]) == len([
                        1 for a, b in _word_pairs(one[4], two[4]) if not _reads_differently(c, a, b, paper)])):
                for pts, (x0, y0, x1, y1, _) in zip(out, (one, two)):
                    pts.extend((y, x) for y in range(y0, y1) for x in (x0, x1 - 1))
    return out


def _word_pairs(first, second):
    for one in first:
        x0, y0, x1, y1 = one[:4]
        near = [(abs(p1 - p0 - x1 + x0) + abs(p0 - x0), k) for k, (p0, q0, p1, q1, *_) in enumerate(second)
                if abs(p0 + p1 - x0 - x1) <= 2 * REACH and abs(q0 - y0) <= REACH and abs(q1 - y1) <= REACH]
        if near:                            # else it moved further, or touches a line there
            yield one, second[min(near)[1]]


def _reads_differently(c, one, two, paper) -> bool:
    change = abs(one[2] - one[0] - two[2] + two[0])
    if change > 6:
        return False                        # not two versions of one word
    if change >= 3 and one[2] - one[0] >= 10:
        return True
    pad = STRICT[0] + 4
    wide, high = (max(b[k + 2] - b[k] for b in (one, two)) + 2 * pad for k in (0, 1))
    contrasts = []
    for (x0, y0, x1, y1, *_), planes in zip((one, two), c.planes):
        contrast = [bytes(abs(v - ground) for v in range(256)) for ground in paper]
        contrasts.append([bytes(map(max, *parts)) if len(parts) > 1 else parts[0] for parts in (
            [p[y * c.width + x0 - 1:y * c.width + x1 + 1].translate(t) for p, t in zip(planes, contrast)]
            for y in range(y0 - 1, y1 + 1))])
    if any(3 * sum(row.count(0) for row in rows) < len(b"".join(rows)) for rows in contrasts):
        return False                        # it does not stand on this paper
    # as black on white, whatever the colours are
    most = max(max(map(max, rows)) for rows in contrasts)
    ink = bytes(255 - min(255, v * 255 // most) for v in range(256))
    cuts = [[(b"\xff" * (wide * (pad - 1)) + b"".join(
        (b"\xff" * (pad - 1) + row.translate(ink)).ljust(wide, b"\xff") for row in rows)
              ).ljust(wide * high, b"\xff")] for rows in contrasts]
    # The strokes of 10 pt letters are thinner than 3 px, arrowheads are not
    if cuts[0] == cuts[1] or any(_core(_bits(cut[0], SOLID), wide) for cut in cuts):
        return False
    rest = _unexplained(*cuts, [_bits(cut[0], TEXT_LEVELS[0][0]) for cut in cuts], wide, high, STRICT,
                        [tuple(cuts)] + _half_pixel_pairs(cuts, wide), TEXT_LEVELS, 2)
    return any(rest)


def _words(dark: int, w: int, h: int) -> list:
    """(x0, y0, x1, y1, boxes of its parts) of all that is shaped like a line of text."""
    # Bridge gaps of 3 px between letters and of 1 px below the dot of an i (a
    # border may be 2 px away). The copies go left and up: x0, y0 are corrected.
    joined = _spread(_spread(dark, 4, 1), 2, w)
    ink, joined = (bin(b)[2:].zfill(w * h)[-w * h:] for b in (dark, joined))
    boxes, above = [], []                   # connected runs, row by row
    for y in range(h):
        row, runs = joined[y * w:(y + 1) * w], []
        for m in re.finditer("1+", row):
            box = [m.start(), y, m.end(), y + 1]
            for start, end, other in above:
                while other[-1] is None:    # merged: follow to the survivor
                    other = other[0]
                if start < m.end() and end > m.start() and other is not box:
                    box[:2] = min(box[0], other[0]), min(box[1], other[1])
                    box[2] = max(box[2], other[2])
                    other[:] = [box, None]
            boxes.append(box)
            runs.append((m.start(), m.end(), box))
        above = runs
    # Letters and words up to GAP px apart form one line of text. (Without this,
    # "f(x)" would sometimes be one word and sometimes two.) Thin pieces are
    # left out: they belong to the border around the text.
    lines = []
    for x0, y0, x1, y1 in sorted((b[0] + 3, b[1] + 1, b[2], b[3]) for b in boxes if b[-1] is not None):
        if (y1 - y0 <= 16 and x1 - x0 <= 150 and sum(
                ink.count("1", y * w + x0, y * w + x1) for y in range(y0, y1)) >= 0.2 * (x1 - x0) * (y1 - y0)):
            for line in lines:
                if (x0 - line[2] <= GAP and
                        2 * (min(y1, line[3]) - max(y0, line[1])) >= min(y1 - y0, line[3] - line[1])):
                    line[1:4] = min(y0, line[1]), max(x1, line[2]), max(y1, line[3])
                    line[4].append((x0, y0, x1, y1))
                    break
            else:
                lines.append([x0, y0, x1, y1, [(x0, y0, x1, y1)]])
    words = []
    for x0, y0, x1, y1, parts in lines:
        rows = [ink[y * w + x0:y * w + x1] for y in range(y0, y1)]
        if 6 <= y1 - y0 <= 16 and x1 - x0 >= 4 and not any("1" * 20 in r for r in rows):
            dark, strokes = (sum(len(re.findall(p, r)) for r in rows) for p in ("1", "1+"))
            # A row of a word crosses many strokes, a row of a line or an arrow one
            # or two; a single letter is at least denser than a line.
            area = (x1 - x0) * (y1 - y0)
            if (dark >= 0.12 * area and strokes >= 2.2 * (y1 - y0) if x1 - x0 >= 15
                    else dark >= 0.25 * area):
                words.append((x0, y0, x1, y1, [p for p in parts if p[2] - p[0] >= 4]))
    return words


def _clusters(points: set, gap: int) -> list:
    points, out = set(points), []
    around = [(j, i) for j in range(-gap, gap + 1) for i in range(-gap, gap + 1)]
    while points:
        stack = [points.pop()]
        cluster = set(stack)
        while stack:
            y, x = stack.pop()
            for j, i in around:
                q = (y + j, x + i)
                if q in points:
                    points.remove(q)
                    cluster.add(q)
                    stack.append(q)
        out.append(cluster)
    return out


def _extent(cluster) -> int:
    ys, xs = zip(*cluster)
    return max(max(ys) - min(ys), max(xs) - min(xs)) + 1


def _worst(points, side) -> int:
    """Most points in any square of this side (on a grid of half squares)."""
    n = Counter()
    for y, x in points:
        for a in (0, side // 2):
            for b in (0, side // 2):
                n[(y + a) // side, (x + b) // side, a, b] += 1
    return max(n.values(), default=0)


# ----------------------------------------------------------------- faint ink
def _faint_differences(c) -> tuple:
    """Pixels whose *strength* has no counterpart, in either direction.

    LEVELS accept any ink >= 20 as the counterpart of black and do not look at
    ink below 140 at all: a line that turned from pale to black, or a pale grid
    that is gone, passes them. Three tests close that hole. All of them look at
    ink of every strength, and leave out labels known to have jumped.

      peak   ink as dark as FAINT_PEAK of this pixel must exist within REACH
      mass   the ink in a square must not be FAINT_MASS times that of the best
             square nearby. Rounding cannot do more than double it (a border
             1 or 2 px thick); opacity 0.4, or dotted for solid, does
      shape  pale parts far from dark ones are amplified to black on white and
             put to the usual window test: pale words are words, too"""
    w, h = c.width, c.height
    skip = []
    for moved in c.moved:
        near = _bitmap(moved, w, h)
        skip.append(_spread(_spread(near, 13, 1), 13, w) >> 6 * (1 + w))
    pairs = list(dict.fromkeys(zip(*c.planes)))
    out = [set(), set()]
    for k in (0, 1):
        for pair in pairs:
            here, there = pair[k], pair[1 - k]
            if min(here) == 255:
                continue
            for test in (_lost_peaks, _lost_mass):
                out[k].update(test(here, there, skip[k], w, h))
    for found, more in zip(out, _paler_words(c, skip)):
        found.update(more)
    return out if any(out) else _pale_shapes(c, skip)


def _paler_words(c, skip) -> list:
    """Unlike that of borders, the ink of a word stays the same wherever it falls
    between the pixels. So words are held to a finer limit than FAINT_MASS."""
    w, out = c.width, [set(), set()]
    for paper, words in c.words:
        contrast = [bytes(abs(v - ground) for v in range(256)) for ground in paper]
        for k in (0, 1):
            for x0, y0, x1, y1, _ in words[k]:
                if skip[k] >> (w * c.height - 1 - (y0 + y1) // 2 * w - (x0 + x1) // 2) & 1:
                    continue
                here = [_ink_in(p, t, w, x0 - 1, y0 - 1, x1 + 1, y1 + 1) for p, t in zip(c.planes[k], contrast)]
                m = here.index(max(here))   # the channel that shows it best
                there = max(_ink_in(c.planes[1 - k][m], contrast[m], w, x0 - 1 + i, y0 - 1 + j, x1 + 1 + i, y1 + 1 + j)
                            for j in range(-2, 3) for i in range(-2, 3))        # a border is 4 px away
                if PALER * there < here[m]:
                    out[k].update((y, x) for y in range(y0, y1) for x in range(x0, x1))
    return out


def _ink_in(plane, contrast, w, x0, y0, x1, y1) -> int:
    return sum(sum(plane[y * w + x0:y * w + x1].translate(contrast)) for y in range(y0, y1))


def _bitmap(points, w, h) -> int:
    digits = bytearray(b"0" * (w * h))
    for y, x in points:
        digits[y * w + x] = 49
    return int(digits, 2)


FAINT = 8               # the least ink that is not nothing (gray!20, very thin: 14)
FAINT_PEAK = 0.33       # a 0.4 pt border comes out as 255 or as 32 + 90, 90 + 90
FAINT_MASS = 2.1
PALER = 1.3             # the same for words


def _lost_peaks(here, there, skip, w, h) -> list:
    lost, level, side = 0, FAINT, 2 * REACH + 1
    while level < 255:
        near = _bits(there, max(1, round(FAINT_PEAK * level)))
        near = _spread(_spread(near, side, 1), side, w) >> REACH * (1 + w)
        lost |= (_bits(here, level) | near) ^ near
        level = max(level + 1, round(1.2 * level))
    lost = (lost | skip) ^ skip
    return [q for cluster in (_clusters(_points(lost, w, h), 1) if lost else [])
            if len(cluster) >= 6 for q in cluster]


def _lost_mass(here, there, skip, w, h) -> list:
    todo = _bits(here, FAINT)
    todo = [(y, x) for y, x in _points((todo | skip) ^ skip, w, h) if not (x | y) & 1]
    if not todo:
        return []
    r, tables = 6, []                       # squares of 13 px
    for plane in (here, there):             # summed-area tables
        table = [[0] * (w + 1)]
        for y in range(h):
            row = plane[y * w:(y + 1) * w].translate(_INVERSE)
            table.append(list(map(int.__add__, table[-1], accumulate(row, initial=0))))
        tables.append(table)

    def mass(table, y, x):
        top, bottom = table[y - r], table[y + r + 1]
        return bottom[x + r + 1] - bottom[x - r] - top[x + r + 1] + top[x - r]
    lost, steps = [], sorted(((j, i) for j in (-5, -3, 0, 3, 5) for i in (-5, -3, 0, 3, 5)),
                             key=lambda s: abs(s[0]) + abs(s[1]))
    for y, x in todo:                       # MARGIN keeps all of this inside
        least = (mass(tables[0], y, x) - 100) / FAINT_MASS
        if all(mass(tables[1], y + j, x + i) < least for j, i in steps):
            lost.append((y, x))
    return [q for cluster in _clusters(lost, 3) if len(cluster) >= 3 for q in cluster]


_INVERSE = bytes(255 - v for v in range(256))


def _pale_shapes(c, skip) -> list:
    w, h = c.width, c.height
    out = [set(), set()]
    darkest = [bytes(map(min, *ps)) if len(ps) > 1 else ps[0] for ps in c.planes]
    for most in (170, 136, 109, 87, 70, 56, 45, 36, 29):     # amplify what is at most this dark
        far, close = [], 0
        for plane in darkest:
            dark = _bits(plane, most)
            far.append(_spread(_spread(dark, 5, 1), 5, w) >> 2 * (1 + w))
            close |= _spread(_spread(dark, 27, 1), 27, w) >> 13 * (1 + w)     # window + REACH + 2
        gain = bytes(255 - min(255, (255 - v) * 255 // most) for v in range(256))
        pale = copy(c)
        pale.planes = []
        for planes, dark in zip(c.planes, far):
            white = int(bin(dark)[2:].zfill(w * h)[-w * h:].translate({48: "00", 49: "ff"}), 16)
            pale.planes.append([(int.from_bytes(p.translate(gain), "big") | white).to_bytes(w * h, "big")
                                for p in planes])
        close |= skip[0] | skip[1]
        todo = [(b | close) ^ close for b in
                (_any(_bits(p, LEVELS[0][0]) for p in ps) for ps in pale.planes)]
        if not any(todo):
            continue
        left = _unexplained(*pale.planes, todo, w, h, STRICT)
        if any(left):
            fine = ([], [])
            for (tx, ty), core in _by_tile(left, w, h)[1].items():
                for pts, more in zip(fine, _second_look(pale, tx * TILE, ty * TILE, core)[0]):
                    pts.extend(more)
            for cluster in _clusters({*fine[0], *fine[1]}, 3):
                if len(cluster) > 2 * TINY:
                    for found, pts in zip(out, fine):
                        found.update(cluster.intersection(pts))
    return out


# ----------------------------------------------------------------------- fills
def _fill_differences(c):
    """Pixels inside areas that are flat in both pictures but differ in colour,
    and [(point, colour here, colour there)] per area. LEVELS is too coarse for
    pale fills: 15 % blue on white is hardly ink."""
    w, h = c.width, c.height
    n = w * h
    flat_a, flat_b = (~_not_flat(c.planes[k], w, n) for k in (0, 1))
    differ = _any(int((int.from_bytes(p, "big") ^ int.from_bytes(q, "big"))
                      .to_bytes(n, "big").translate(b"0" + b"1" * 255), 2)
                  for p, q in zip(*c.planes))
    todo = differ & flat_a & flat_b
    if not todo:
        return [], []
    # Drop strips thinner than 3 px: there two borders have merely moved.
    todo = _spread(_spread(_core(todo, w), 3, 1), 3, w)
    bad, areas = [], []
    pairs = {}
    for y, x in _points(todo, w, h):
        i = y * w + x
        pairs.setdefault((bytes(p[i] for p in c.planes[0]), bytes(q[i] for q in c.planes[1])),
                         []).append((y, x))
    for (one, two), pts in sorted(pairs.items(), key=lambda t: -len(t[1]))[:24]:
        if max(abs(p - q) for p, q in zip(one, two)) < FILL_STEP:
            continue
        # Moved, not recoloured, if the colour is found close by after all.
        lost = _nowhere_near(c.planes[1], one, w, h, pts) or _nowhere_near(c.planes[0], two, w, h, pts)
        if len(lost) >= 9:
            bad += lost
            areas.append((lost, one, two))
    return bad, areas


def _not_flat(planes, w, n) -> int:
    """Bitmap: the pixel differs from one of its eight neighbours."""
    edges = 0
    for plane in planes:
        p = int.from_bytes(plane, "big")
        for step in (1, w):
            edges |= p ^ (p >> 8 * step)
    bits = int(edges.to_bytes(n, "big").translate(b"0" + b"1" * 255), 2)
    return _spread(_spread(bits, 3, 1), 3, w) >> (1 + w) | bits


def _nowhere_near(planes, colour, w, h, pts) -> list:
    same = (1 << (w * h)) - 1
    for plane, v in zip(planes, colour):
        same &= int(plane.translate(bytes(49 if abs(v - u) < FILL_STEP // 2 else 48
                                          for u in range(256))), 2)
    same &= same >> 1                       # a single pixel may be anti-aliasing
    side = 2 * (REACH + 1) + 1
    near = _spread(_spread(same, side, 1), side, w) >> (REACH + 1) * (1 + w)
    near = bin(near)[2:].zfill(w * h)[-w * h:]
    return [(y, x) for y, x in pts if near[y * w + x] == "0"]


# ------------------------------------------------------------------------ hint
def _hint(c, a, b, missing, extra, recoloured, colours, grown) -> str:
    def where(points):
        ys, xs = zip(*points)
        x = (sum(xs) / len(xs) - c.origin[0]) / a[0]
        y = (sum(ys) / len(ys) - c.origin[1]) / a[1]
        x, y = min(1.0, max(0.0, x)), min(1.0, max(0.0, y))
        name = (("top ", "", "bottom ")[min(2, int(3 * y))]
                + ("left", "centre", "right")[min(2, int(3 * x))])
        return f"at the {name} ({100 * x:.0f}% from the left, {100 * y:.0f}% from the top)"

    def hexa(colour):
        return "#" + "".join(f"{v:02X}" for v in (colour * 3)[:3])
    out = []
    lost, added = set(missing), set(extra)
    found = {"missing": [], "extra": [], "changed": []}
    if len(lost) + len(added) < 4000:
        for cluster in sorted(_clusters(lost | added, 6), key=len, reverse=True):
            share = len(cluster & lost) / len(cluster)
            found["missing" if share > 0.8 else "extra" if share < 0.2 else "changed"].append(cluster)
    texts = {"missing": "Something of the original is missing {}.",
             "extra": "Something is drawn that the original does not have {}.",
             "changed": "Something is drawn differently from the original {}: check the label text,"
                        " the arrowhead, the line (solid, dashed, bent), its colour and its position."}
    for kind, clusters in found.items():
        if clusters:
            out.append(texts[kind].format(" and ".join(where(k) for k in clusters[:2])))
    for points, one, two in colours[:2]:
        out.append(f"The fill colour {where(points)} should be about {hexa(one)}, not {hexa(two)}.")
    if grown > 0.1:
        out.append(f"The whole picture should be about {a[0] / b[0]:.2f} times as wide"
                   f" and {a[1] / b[1]:.2f} times as high.")
    return " ".join(out) or "Most of the picture differs from the original."
