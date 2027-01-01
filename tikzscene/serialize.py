"""E : Scene -> TikZ.

A pure function: the same scene always gives the same text, and the input
is never modified. Every line has one fixed shape, which is what lets
parse.py invert it exactly.
"""
from __future__ import annotations

from .model import BEGIN, END, HEADER, NAMED, PLACES, TIPS, color_name, mm_to_cm, percent, pt_text, signed, validate

PREAMBLE = (
    "\\documentclass[tikz,border=4pt]{standalone}\n"
    "\\usetikzlibrary{arrows.meta,shapes.geometric}\n"
    "\\usepackage{amsmath,amssymb,bm,mathrsfs}\n"
)


def to_tikz(scene: dict) -> str:
    """The tikzpicture environment, ready to paste into a document."""
    validate(scene)
    out = [HEADER, BEGIN]
    for hex6 in sorted(_custom_colours(scene)):
        out.append(f"  \\definecolor{{{color_name(hex6)}}}{{HTML}}{{{hex6[1:]}}}")
    out += ["  " + _curve(c) for c in scene.get("curves", ())]
    out += ["  " + _node(n) for n in scene["nodes"]]
    points = {n["id"] for n in scene["nodes"] if n["shape"] == "point"}
    out += ["  " + _edge(e, points) for e in scene["edges"]]
    out.append(END)
    return "\n".join(out) + "\n"


def wrap_document(tikz: str) -> str:
    """A standalone document around one or more tikzpictures."""
    return PREAMBLE + "\\begin{document}\n" + tikz + "\\end{document}\n"


def to_document(scene: dict) -> str:
    return wrap_document(to_tikz(scene))


def _custom_colours(scene):
    used = set()
    for n in scene["nodes"]:
        used.update(n[f] for f in ("draw", "fill", "textcolor") if f in n)
    for e in scene["edges"]:
        if "color" in e:
            used.add(e["color"])
    for c in scene.get("curves", ()):
        used.update(c[f] for f in ("draw", "fill") if f in c)
    return used - set(NAMED)


def _stroke(o):
    """Width and dashes, as options."""
    width = o.get("width")
    return ([] if width is None else [width] if isinstance(width, str) else [f"line width={pt_text(width)}pt"]) \
        + ["dashed"] * ("dashed" in o) + [o[f] for f in ("dash",) if f in o]


def _rounded(o):
    r = o.get("rounded")
    return [] if r is None else ["rounded corners"] if r is True else [f"rounded corners={pt_text(r)}pt"]


def _curve(c):
    opts = [_tips(c)] if "arrow" in c else []
    if c.get("draw", "#000000") != "#000000":
        opts.append(f"draw={color_name(c['draw'])}")
    if "fill" in c:
        opts.append(f"fill={color_name(c['fill'])}")
    if "opacity" in c:
        opts.append(f"{'fill ' * ('fill' in c)}opacity={percent(c['opacity'])}")
    opts += _stroke(c) + _rounded(c)
    o = f"[{', '.join(opts)}]" if opts else ""
    points = [f"({mm_to_cm(x)},{mm_to_cm(y)})" for x, y in c["points"]]
    verb = "\\draw" if "draw" in c else "\\fill"
    if "handles" in c:
        path = points[0]
        for q, to in zip(c["handles"], points[1:] + ["cycle"]):
            path += f" -- {to}" if q is None else " .. controls ({},{}) and ({},{}) .. ".format(*map(mm_to_cm, q)) + to
        return f"{verb}{o} {path};"
    if c.get("tension") == 0:
        return f"{verb}{o} {' -- '.join(points + ['cycle'] * ('closed' in c))};"
    return (f"{verb}{o} plot[smooth{' cycle' * ('closed' in c)}, tension={mm_to_cm(c.get('tension', 7))}]"
            f" coordinates {{{' '.join(points)}}};")


def round_ends(e, points) -> bool:
    """Lines that meet in a point: round ends close the corner between them."""
    return bool({e["from"], e["to"]} & points) and not (e.get("dashed") or "dash" in e or e.get("double"))


def _node(n):
    if n["shape"] == "point":
        return f"\\coordinate ({n['id']}) at ({mm_to_cm(n['x'])},{mm_to_cm(n['y'])});"
    opts = []
    if n["shape"] != "rectangle":
        opts.append(n["shape"])
    if "aspect" in n:
        opts.append(f"aspect={mm_to_cm(n['aspect'])}")       # tenths, as with lengths
    if "draw" in n:
        opts.append("draw" if n["draw"] == "#000000" else f"draw={color_name(n['draw'])}")
    if "fill" in n:
        opts.append(f"fill={color_name(n['fill'])}")
    if "opacity" in n:
        opts += [f"fill opacity={percent(n['opacity'])}", "text opacity=1"]
    if "textcolor" in n:
        opts.append(f"text={color_name(n['textcolor'])}")
    opts += _stroke(n)
    opts += ["double"] * ("double" in n) + _rounded(n)
    w, h = n.get("minw"), n.get("minh")
    if w is not None and w == h:
        opts.append(f"minimum size={mm_to_cm(w)}cm")
    else:
        if w is not None:
            opts.append(f"minimum width={mm_to_cm(w)}cm")
        if h is not None:
            opts.append(f"minimum height={mm_to_cm(h)}cm")
    if "pad" in n:
        opts.append(f"inner sep={pt_text(n['pad'])}pt")
    if "rotate" in n:
        opts.append(f"rotate={signed(n['rotate'])}")
    if "scale" in n:
        opts.append(f"scale={pt_text(n['scale'])}")
    o = f"[{', '.join(opts)}]" if opts else ""
    return (f"\\node{o} ({n['id']}) at ({mm_to_cm(n['x'])},{mm_to_cm(n['y'])})"
            f" {{{n.get('label', '')}}};")


def _tips(e):
    """`->` while every tip is the default; else both ends by name: {Bar}-{Stealth}."""
    if not (e.get("double") or "starttip" in e or "endtip" in e):
        return e["arrow"]
    plain = "Implies" if e.get("double") else "Stealth"
    start, end = (f"{{{TIPS.get(e.get(f), plain)}}}" if sign in e["arrow"] else ""
                  for f, sign in (("starttip", "<"), ("endtip", ">")))
    return f"{start}-{end}"


def way(e) -> str:
    """What stands between the two ends."""
    b = e.get("bend")
    if "loop" in e:
        how = [f"loop {e['loop']}"]
    elif "out" in e:
        how = [f"out={signed(e['out'])}", f"in={signed(e['in'])}"] + ["loop"] * (e["from"] == e["to"] and "loose" not in e)
    elif b is None:
        return e.get("route", "--")
    else:
        how = [f"bend {'left' if b > 0 else 'right'}={abs(b)}"]
    if "loose" in e:
        how.append(f"looseness={pt_text(e['loose'])}")
    return f"to[{', '.join(how)}]"


def _edge(e, points=frozenset()):
    opts = []
    if "arrow" in e:
        opts.append(_tips(e))
    if "color" in e:
        opts.append(f"draw={color_name(e['color'])}")
    if "opacity" in e:
        opts.append(f"opacity={percent(e['opacity'])}")
    opts += _stroke(e) + _rounded(e)
    if e.get("double"):
        opts.append("double")
    opts += [f"shorten {sign}={pt_text(e[f])}pt" for f, sign in (("gapstart", "<"), ("gapend", ">")) if f in e]
    if round_ends(e, points):
        opts.append("line cap=round")
    o = f"[{', '.join(opts)}]" if opts else ""
    where = f"pos={percent(e['pos'])}" if "pos" in e else "midway"
    sides = (e["place"], PLACES[e["place"]]) if "place" in e else ("auto", "auto, swap")
    lab = "".join(f" node[{where}, {side}] {{{e[f]}}}" for f, side in zip(("label", "label2"), sides) if f in e)
    return f"\\draw{o} ({e['from']}) {way(e)}{lab} ({e['to']});"
