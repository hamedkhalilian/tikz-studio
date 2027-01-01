"""Random canonical scenes for property tests -- stdlib `random`, seeded.

The library Hypothesis would add *shrinking* (it reduces a failing input to
a minimal one); this keeps the suite dependency-free. Values are biased
toward the boundaries, because that is where bugs live."""
from __future__ import annotations

import math
import random

from tikzscene.model import (ARROWS, ASPECT, BEND_MAX, CURVE_LIMIT_PT, DASHES, GAP, LABEL_MAX, LINE_MAX, LINE_WIDTH, LOOPS, LOOSE, OPACITY, PAD_MAX, PLACES, POS, RADIUS,
                             ROUTES, SCALE, SHAPES, SIZE_MAX, SIZE_MIN, TIPS, WIDTH, WIDTHS, XY_MAX, curve_gap_pt, curve_span_pt)

_TOKENS = ["a", "Q", "7", " ", "-", "(1)", "W", r"\%", r"\#", r"\&", r"$x^2$",
           r"$\Delta r_t$", r"\textbf{b}", r"{\itshape c}"]
_LOWER = "abcdefghijklmnopqrstuvwxyz"


def _int(rng, lo, hi):
    """Boundary-biased integer in [lo, hi]."""
    return rng.choice([lo, hi, max(lo, min(hi, 0)), rng.randint(lo, hi)])


def _num(rng, lo, hi):
    """Mostly whole, else with one or two decimals."""
    if rng.random() < 0.6:
        return _int(rng, math.ceil(lo), hi)
    v = rng.choice([lo, rng.randint(round(lo * 100), hi * 100) / 100, rng.randint(math.ceil(lo * 10), hi * 10) / 10])
    return int(v) if v == int(v) else v


def width(rng):
    if rng.random() < 0.6:
        return rng.choice(WIDTHS)
    v = _num(rng, *WIDTH)
    return 3 if v in LINE_WIDTH.values() else v


def other(rng, lo, hi, *not_these):
    """A number in the range that is none of the defaults."""
    while True:
        v = _num(rng, lo, hi)
        if v not in not_these:
            return v


def radius(rng):
    return True if rng.random() < 0.5 else other(rng, *RADIUS, 4)


def dashes(rng, o):
    if rng.random() < 0.3:
        o["dashed"] = True
    elif rng.random() < 0.3:
        o["dash"] = rng.choice(DASHES)


def colour(rng, black_ok=True):
    c = rng.choice(["#000000", "#FFFFFF", "#%06X" % rng.randrange(1 << 24),
                    "#%06X" % rng.randrange(1 << 24)])
    return c if black_ok or c != "#000000" else "#FFFFFF"


def label(rng):
    if rng.random() < 0.1:                      # stress the extent estimate
        return "W" * rng.randint(1, LINE_MAX)
    out = ""
    for _ in range(rng.randint(1, 10)):
        t = rng.choice(_TOKENS)
        if len(out) + len(t) > LABEL_MAX:
            break
        out += t
    return out or "a"


def ids(rng, k):
    out = []
    while len(out) < k:
        i = rng.choice(_LOWER) + "".join(
            rng.choice(_LOWER + "0123456789") for _ in range(rng.randint(0, 5)))
        if i not in out:
            out.append(i)
    return out


def node(rng, nid):
    shape = rng.choice(SHAPES)
    n = {"id": nid, "shape": shape,
         "x": _num(rng, -XY_MAX, XY_MAX), "y": _num(rng, -XY_MAX, XY_MAX)}
    if shape == "point":
        return n
    if rng.random() < 0.5:
        n["minw"] = _num(rng, SIZE_MIN, SIZE_MAX)
    if rng.random() < 0.5:
        n["minh"] = n["minw"] if "minw" in n and rng.random() < 0.4 else _num(rng, SIZE_MIN, SIZE_MAX)
    if rng.random() < 0.4:
        n["pad"] = _num(rng, 0, PAD_MAX)
    if rng.random() < 0.5:
        n["draw"] = colour(rng)
    if rng.random() < 0.5:
        n["fill"] = colour(rng)
    if rng.random() < 0.3:
        n["textcolor"] = colour(rng, black_ok=False)
    if "draw" in n and rng.random() < 0.5:
        n["width"] = width(rng)
        dashes(rng, n)
        if "dashed" not in n and "dash" not in n and rng.random() < 0.3:
            n["double"] = True
    if "fill" in n and rng.random() < 0.2:
        n["opacity"] = _int(rng, *OPACITY)
    if rng.random() < 0.2:
        n["rotate"] = other(rng, -179, 180, 0)
    if rng.random() < 0.2:
        n["scale"] = other(rng, *SCALE, 1)
    if shape == "rectangle" and rng.random() < 0.5:
        n["rounded"] = radius(rng)
    if shape == "diamond" and rng.random() < 0.6:
        n["aspect"] = rng.choice([*ASPECT, 20, 9, 11, rng.randint(11, ASPECT[1])])
    if rng.random() < 0.7:
        n["label"] = label(rng)
    return n


def edge(rng, a, b):
    e = {"from": a["id"], "to": b["id"]}
    if rng.random() < 0.7:
        e["arrow"] = rng.choice(ARROWS)
    if a is b and rng.random() < 0.7:
        e["loop"] = rng.choice([*LOOPS])
    elif (a is b or rng.random() < 0.3) and curve_span_pt(e, a, b) <= CURVE_LIMIT_PT:
        e["out"], e["in"] = other(rng, -180, 180, -180), other(rng, -180, 180, -180)
    elif a is b:
        e["loop"] = "above"
    elif rng.random() < 0.2:
        e["route"] = rng.choice(ROUTES)
        if rng.random() < 0.5:
            e["rounded"] = radius(rng)
    elif rng.random() < 0.5 and max(curve_gap_pt(a, b)) <= CURVE_LIMIT_PT:
        e["bend"] = rng.choice([1, BEND_MAX, rng.randint(1, BEND_MAX)]) * rng.choice([1, -1])
    if e.keys() & {"bend", "loop", "out"} and rng.random() < 0.4:
        e["loose"] = other(rng, *LOOSE, 8 if a is b else 1)
        if curve_span_pt(e, a, b) > CURVE_LIMIT_PT:
            del e["loose"]
    for f in ("gapstart", "gapend"):
        if rng.random() < 0.15:
            e[f] = _num(rng, *GAP)
    if rng.random() < 0.5:
        e["color"] = colour(rng, black_ok=False)
    if rng.random() < 0.3:
        e["width"] = width(rng)
    style = rng.choice(["solid", "solid", "dashed", "dash", "double"])
    if style == "double" or style == "dashed":
        e[style] = True
    elif style == "dash":
        e["dash"] = rng.choice(DASHES)
    for f, sign in (("starttip", "<"), ("endtip", ">")):
        if sign in e.get("arrow", "") and style != "double" and rng.random() < 0.5:
            e[f] = rng.choice([*TIPS])
    if rng.random() < 0.4:
        e["label"] = label(rng)
        if a is not b and rng.random() < 0.4:
            e["label2"] = label(rng)
        if rng.random() < 0.3:
            e["place"] = rng.choice([*PLACES])
        if rng.random() < 0.5:
            e["pos"] = rng.choice([*POS, 10, 30, 49, 51, rng.randint(51, POS[1])])
    elif rng.random() < 0.2:
        e["opacity"] = _int(rng, *OPACITY)
    return e


def curve(rng):
    c = {"points": [[_num(rng, -XY_MAX, XY_MAX), _num(rng, -XY_MAX, XY_MAX)] for _ in range(rng.choice([3, 4, 6, 60]))]}
    if rng.random() < 0.6:
        c["closed"] = True
    elif rng.random() < 0.3:
        c["points"] = c["points"][:2]
    if rng.random() < 0.3:
        pieces = len(c["points"]) - ("closed" not in c)
        c["handles"] = [[_num(rng, -XY_MAX, XY_MAX) for _ in range(4)] if i == 0 or rng.random() < 0.6 else None for i in range(pieces)]
        if pieces > 1:
            rng.shuffle(c["handles"])
    elif rng.random() < 0.5:
        c["tension"] = rng.choice([0, 0, 0, 1, 5, 5.5, 6, 8, 10, 20])
        if c["tension"] == 0 and rng.random() < 0.5:
            c["rounded"] = radius(rng)
    if rng.random() < 0.2:
        c["opacity"] = _int(rng, *OPACITY)
    if rng.random() < 0.5:
        c["fill"] = colour(rng)
    if "fill" not in c or rng.random() < 0.7:
        c["draw"] = colour(rng)
        if rng.random() < 0.4:
            c["width"] = width(rng)
        dashes(rng, c)
        if "closed" not in c and rng.random() < 0.6:
            c["arrow"] = rng.choice(ARROWS)
            for f, sign in (("starttip", "<"), ("endtip", ">")):
                if sign in c["arrow"] and rng.random() < 0.5:
                    c[f] = rng.choice([*TIPS])
    return c


def scene(rng):
    nodes = [node(rng, i) for i in ids(rng, rng.randint(0, 6))]
    edges = []
    if len(nodes) >= 2:
        for _ in range(rng.randint(0, 6)):
            a, b = rng.sample(nodes, 2) if rng.random() < 0.9 else [rng.choice(nodes)] * 2
            edges.append(edge(rng, a, b))
    s = {"version": 1, "nodes": nodes, "edges": edges}
    if rng.random() < 0.4:
        s["curves"] = [curve(rng) for _ in range(rng.randint(1, 3))]
    return s


def near(rng):
    """Small scenes (nodes within 12 cm) so bent edges actually occur."""
    s = scene(rng)
    for n in s["nodes"]:
        n["x"], n["y"] = rng.randint(-60, 60), rng.randint(-60, 60)
        n.pop("minw", None), n.pop("minh", None)
        if len(n.get("label", "")) > 20:
            n["label"] = "a"            # replace, never truncate: cuts break braces
    by_id = {n["id"]: n for n in s["nodes"]}
    s["edges"] = [edge(rng, by_id[e["from"]], by_id[e["to"]]) for e in s["edges"]]
    return s
