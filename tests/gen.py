"""Random canonical scenes for property tests -- stdlib `random`, seeded.

The library Hypothesis would add *shrinking* (it reduces a failing input to
a minimal one); this keeps the suite dependency-free. Values are biased
toward the boundaries, because that is where bugs live."""
from __future__ import annotations

import random

from tikzscene.model import (ARROWS, ASPECT, BEND_MAX, CURVE_LIMIT_PT, DASHES, LABEL_MAX, LINE_MAX, PAD_MAX, POS, SHAPES,
                             SIZE_MAX, TIPS, WIDTHS, XY_MAX, curve_gap_pt)

_TOKENS = ["a", "Q", "7", " ", "-", "(1)", "W", r"\%", r"\#", r"\&", r"$x^2$",
           r"$\Delta r_t$", r"\textbf{b}", r"{\itshape c}"]
_LOWER = "abcdefghijklmnopqrstuvwxyz"


def _int(rng, lo, hi):
    """Boundary-biased integer in [lo, hi]."""
    return rng.choice([lo, hi, max(lo, min(hi, 0)), rng.randint(lo, hi)])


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
         "x": _int(rng, -XY_MAX, XY_MAX), "y": _int(rng, -XY_MAX, XY_MAX)}
    if shape == "point":
        return n
    if rng.random() < 0.5:
        n["minw"] = _int(rng, 1, SIZE_MAX)
    if rng.random() < 0.5:
        n["minh"] = n["minw"] if "minw" in n and rng.random() < 0.4 else _int(rng, 1, SIZE_MAX)
    if rng.random() < 0.4:
        n["pad"] = _int(rng, 0, PAD_MAX)
    if rng.random() < 0.5:
        n["draw"] = colour(rng)
    if rng.random() < 0.5:
        n["fill"] = colour(rng)
    if rng.random() < 0.3:
        n["textcolor"] = colour(rng, black_ok=False)
    if "draw" in n and rng.random() < 0.5:
        n["width"] = rng.choice(WIDTHS)
    if shape == "rectangle" and rng.random() < 0.5:
        n["rounded"] = True
    if shape == "diamond" and rng.random() < 0.6:
        n["aspect"] = rng.choice([*ASPECT, 20, 9, 11, rng.randint(11, ASPECT[1])])
    if rng.random() < 0.7:
        n["label"] = label(rng)
    return n


def edge(rng, a, b):
    e = {"from": a["id"], "to": b["id"]}
    if rng.random() < 0.7:
        e["arrow"] = rng.choice(ARROWS)
    if rng.random() < 0.5 and max(curve_gap_pt(a, b)) <= CURVE_LIMIT_PT:
        e["bend"] = rng.choice([1, BEND_MAX, rng.randint(1, BEND_MAX)]) * rng.choice([1, -1])
    if rng.random() < 0.5:
        e["color"] = colour(rng, black_ok=False)
    if rng.random() < 0.3:
        e["width"] = rng.choice(WIDTHS)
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
        if rng.random() < 0.4:
            e["label2"] = label(rng)
        if rng.random() < 0.5:
            e["pos"] = rng.choice([*POS, 10, 30, 49, 51, rng.randint(51, POS[1])])
    return e


def curve(rng):
    c = {"points": [[_int(rng, -XY_MAX, XY_MAX), _int(rng, -XY_MAX, XY_MAX)] for _ in range(rng.choice([3, 4, 6, 60]))]}
    if rng.random() < 0.6:
        c["closed"] = True
    elif rng.random() < 0.3:
        c["points"] = c["points"][:2]
    if rng.random() < 0.5:
        c["tension"] = rng.choice([0, 1, 5, 6, 8, 10, 20])
    if rng.random() < 0.5:
        c["fill"] = colour(rng)
    if "fill" not in c or rng.random() < 0.7:
        c["draw"] = colour(rng)
        if rng.random() < 0.4:
            c["width"] = rng.choice(WIDTHS)
        if rng.random() < 0.3:
            c["dashed"] = True
        elif rng.random() < 0.3:
            c["dash"] = rng.choice(DASHES)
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
            a, b = rng.sample(nodes, 2)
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
