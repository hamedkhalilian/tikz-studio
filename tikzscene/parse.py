"""D : TikZ -> Scene, for exactly the dialect serialize.py writes.

Anything outside that dialect raises NotOurDialect. In the import pipeline
this is the fast path: try D first, and only foreign TikZ goes to the LLM.
"""
from __future__ import annotations

import re

from .model import (ARROWS, BEGIN, DASHES, END, LINE_WIDTH, NAMED_INV, PLACES, ROUTES, TIPS, VERSION, WIDTHS,
                    cm_to_mm, color_hex, pt_number, validate)
from .serialize import round_ends, way, wrap_document


class NotOurDialect(ValueError):
    """This TikZ was not written by serialize.to_tikz."""


_ID = r"[a-z][a-z0-9]*"
_NUM = r"-?\d+(?:\.\d+)?"
_COLOUR_RE = re.compile(r"\\definecolor\{c([0-9A-F]{6})\}\{HTML\}\{([0-9A-F]{6})\}")
_NODE_RE = re.compile(rf"\\node(?:\[([^\]]*)\])? \(({_ID})\) at \(({_NUM}),({_NUM})\) (?=\{{)")
_DRAW_RE = re.compile(rf"\\draw(?:\[((?:[^\]{{}}]|\{{[^{{}}]*\}})*)\])? \(({_ID})\) (--|-\||\|-|to\[([^\]]*)\])")
_TIPS_RE = re.compile(r"(?:\{([^{}]*)\})?-(?:\{([^{}]*)\})?")
_TIP_NAMES = {tikz: name for name, tikz in TIPS.items()}
_CURVE_RE = re.compile(rf"\\(draw|fill)(?:\[((?:[^\]{{}}]|\{{[^{{}}]*\}})*)\])? plot\[smooth( cycle)?, tension=({_NUM})\]"
                       rf" coordinates \{{(\({_NUM},{_NUM}\)(?: \({_NUM},{_NUM}\))*)\}};")
_PAIR = rf"\({_NUM},{_NUM}\)"
_PIECE = rf"(?: -- | \.\. controls {_PAIR} and {_PAIR} \.\. )(?:{_PAIR}|cycle(?=;))"
_PATH_RE = re.compile(rf"\\(draw|fill)(?:\[((?:[^\]{{}}]|\{{[^{{}}]*\}})*)\])? ({_PAIR}(?:{_PIECE})*);")
_CURVE_LINE = re.compile(r"\\(draw|fill)(\[.*\])? (plot|\([-0-9])")
_POINT_RE = re.compile(rf"\\coordinate \(({_ID})\) at \(({_NUM}),({_NUM})\);")
_TARGET_RE = re.compile(rf" \(({_ID})\);")
_EDGE_LABEL = re.compile(r" node\[(?:midway|pos=0\.([0-9]{1,2})), (auto, swap|auto|above|below|left|right)\] ")
*_OPEN, _CLOSE = wrap_document("").splitlines()


def from_tikz(src: str) -> dict:
    lines = [ln.strip() for ln in src.splitlines()]
    lines = [ln for ln in lines if ln and not ln.startswith("%")]
    for opening in (_OPEN, [ln.replace(",bm,mathrsfs", "") for ln in _OPEN], [ln for ln in _OPEN if "amssymb" not in ln]):      # older files have fewer packages
        if lines[:len(opening)] == opening and lines[-1] == _CLOSE:
            lines = lines[len(opening):-1]            # the whole .tex file that we write ourselves
            break
    if len(lines) < 2 or lines[0] != BEGIN or lines[-1] != END:
        raise NotOurDialect("expected exactly one TikZ Studio tikzpicture")
    defined, curves, nodes, edges, stage = set(), [], [], [], 0
    for ln in lines[1:-1]:
        if ln.startswith("\\definecolor"):
            _in_order(stage == 0, ln)
            defined.add(_colour_def(ln))
        elif _CURVE_LINE.match(ln):
            _in_order(stage == 0, ln)
            curves.append(_curve(ln, defined))
        elif ln.startswith("\\node"):
            _in_order(stage <= 1, ln)
            stage = 1
            nodes.append(_node(ln, defined))
        elif ln.startswith("\\coordinate"):
            _in_order(stage <= 1, ln)
            stage = 1
            m = _POINT_RE.fullmatch(ln)
            if not m:
                raise NotOurDialect(f"not a TikZ Studio point: {ln}")
            nodes.append({"id": m[1], "shape": "point", "x": _mm(m[2]), "y": _mm(m[3])})
        elif ln.startswith("\\draw"):
            stage = 2
            e, rounded = _edge(ln, defined)
            if rounded != round_ends(e, {n["id"] for n in nodes if n["shape"] == "point"}):
                raise NotOurDialect(f"line cap=round belongs to plain lines at a point, and only there: {ln}")
            edges.append(e)
        else:
            raise NotOurDialect(f"unexpected line: {ln}")
        if curves and stage == 0 and ln.startswith("\\definecolor"):
            _in_order(False, ln)
    scene = {"version": VERSION, "nodes": nodes, "edges": edges}
    if curves:
        scene["curves"] = curves
    validate(scene)            # dialect-shaped but invalid -> SceneError
    return scene


def _in_order(ok, ln):
    if not ok:
        raise NotOurDialect(f"out of order (colours, curves, nodes, edges): {ln}")


def _colour_def(ln):
    m = _COLOUR_RE.fullmatch(ln)
    if not m or m.group(1) != m.group(2):
        raise NotOurDialect(f"unexpected colour definition: {ln}")
    return "c" + m.group(1)


def _hex(name, defined):
    try:
        h = color_hex(name)
    except ValueError as exc:
        raise NotOurDialect(str(exc)) from None
    if name not in NAMED_INV and name not in defined:
        raise NotOurDialect(f"colour {name!r} is used but never defined")
    return h


def _mm(s):
    try:
        return cm_to_mm(s)
    except ValueError as exc:
        raise NotOurDialect(str(exc)) from None


def _pts(s):
    if not s.endswith("pt"):
        raise NotOurDialect(f"expected a length in pt: {s!r}")
    try:
        return pt_number(s[:-2])
    except ValueError as exc:
        raise NotOurDialect(str(exc)) from None


def _signed(s):
    v = _pts(s[s[:1] == "-":] + "pt")
    return -v if s[:1] == "-" else v


def _percent(s):
    m = re.fullmatch(r"0\.([0-9]{1,2})", s)
    if not m:
        raise NotOurDialect(f"expected a share like 0.3: {s!r}")
    return int(m[1].ljust(2, "0"))


def _length(v):
    if not v.endswith("cm"):
        raise NotOurDialect(f"expected a length in cm: {v!r}")
    return _mm(v[:-2])


def _split(opts):
    return [] if opts is None else [o.strip() for o in opts.split(",")]


def _group(s, i):
    """(content, end) of the balanced {...} that starts at s[i]."""
    if i >= len(s) or s[i] != "{":
        raise NotOurDialect("expected '{'")
    depth, j = 0, i
    while j < len(s):
        c = s[j]
        if c == "\\":
            j += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
        j += 1
    raise NotOurDialect("unterminated '{'")


def _node(ln, defined):
    m = _NODE_RE.match(ln)
    if not m:
        raise NotOurDialect(f"not a TikZ Studio node: {ln}")
    opts, nid, x, y = m.groups()
    n = {"id": nid, "shape": "rectangle", "x": _mm(x), "y": _mm(y)}
    for o in _split(opts):
        if o in ("circle", "ellipse", "diamond"):
            n["shape"] = o
        elif re.fullmatch(r"aspect=[0-9](?:\.[0-9])?", o):
            n["aspect"] = _mm(o[7:])
        elif o == "draw":
            n["draw"] = "#000000"
        elif o.startswith("draw="):
            n["draw"] = _hex(o[5:], defined)
        elif o.startswith("fill="):
            n["fill"] = _hex(o[5:], defined)
        elif o.startswith("text="):
            n["textcolor"] = _hex(o[5:], defined)
        elif _stroke_option(n, o):
            pass
        elif _round_option(n, o):
            pass
        elif o == "double":
            n["double"] = True
        elif o.startswith("fill opacity=") and "text opacity=1" in _split(opts):
            n["opacity"] = _percent(o[13:])
        elif o == "text opacity=1" and "opacity" in n:
            pass
        elif o.startswith("rotate="):
            n["rotate"] = _signed(o[7:])
        elif o.startswith("scale="):
            n["scale"] = _pts(o[6:] + "pt")
        elif o.startswith("minimum size="):
            n["minw"] = n["minh"] = _length(o[13:])
        elif o.startswith("minimum width="):
            n["minw"] = _length(o[14:])
        elif o.startswith("minimum height="):
            n["minh"] = _length(o[15:])
        elif o.startswith("inner sep="):
            n["pad"] = _pts(o[10:])
        else:
            raise NotOurDialect(f"unknown node option {o!r}")
    label, j = _group(ln, m.end())
    if ln[j:] != ";":
        raise NotOurDialect(f"trailing text after node: {ln[j:]!r}")
    if label:
        n["label"] = label
    return n


def _round_option(e, o) -> bool:
    if o == "rounded corners":
        e["rounded"] = True
    elif o.startswith("rounded corners="):
        e["rounded"] = _pts(o[16:])
    else:
        return False
    return True


def _stroke_option(e, o) -> bool:
    """Width and dashes: what borders, curves and edges share."""
    if o in WIDTHS:
        e["width"] = o
    elif o.startswith("line width="):
        e["width"] = _pts(o[11:])
        if e["width"] in LINE_WIDTH.values():
            raise NotOurDialect(f"a line width that has a name: {o!r}")
    elif o == "dashed":
        e["dashed"] = True
    elif o in DASHES:
        e["dash"] = o
    else:
        return False
    return True


def _line_option(e, o):
    """What curves and edges share. Returns the tips if they are given by name."""
    if o in ARROWS:
        e["arrow"] = o
    elif _stroke_option(e, o):
        pass
    elif _TIPS_RE.fullmatch(o) and o != "-":
        return _TIPS_RE.fullmatch(o).groups()
    else:
        raise NotOurDialect(f"unknown option {o!r}")
    return None


def _named_tips(e, tips):
    if tips:
        e["arrow"] = "<" * (tips[0] is not None) + "-" + ">" * (tips[1] is not None)
        plain = "Implies" if e.get("double") else "Stealth"
        for f, name in zip(("starttip", "endtip"), tips):
            if name in _TIP_NAMES:
                e[f] = _TIP_NAMES[name]
            elif name not in (None, plain):
                raise NotOurDialect(f"unknown arrow tip {name!r}")
        if not e.get("double") and not {"starttip", "endtip"} & set(e):
            raise NotOurDialect("arrow tips by name where '->' would do")


def _curve(ln, defined):
    m, path, handles = _CURVE_RE.fullmatch(ln), _PATH_RE.fullmatch(ln), []
    if m:
        kind, opts, closed, tension, points = m.groups()
    elif path:
        kind, opts, points = path.groups()
        closed, tension = points.endswith("cycle"), "0"
        for h in re.findall(rf" -- | \.\. controls \(({_NUM}),({_NUM})\) and \(({_NUM}),({_NUM})\) \.\. ", points):
            handles.append([_mm(v) for v in h] if h[0] else None)
        points = " ".join(re.findall(rf"(?:^| -- | \.\. )({_PAIR})", points))
    else:
        raise NotOurDialect(f"not a TikZ Studio curve: {ln}")
    c = {"points": [[_mm(v) for v in q.split(",")] for q in points[1:-1].split(") (")]}
    if closed:
        c["closed"] = True
    if any(handles):
        c["handles"] = handles
    elif _mm(tension) != 7:
        c["tension"] = _mm(tension)
    if kind == "draw":
        c["draw"] = "#000000"
    tips = None
    for o in _split(opts):
        if o.startswith("draw=") and kind == "draw":
            c["draw"] = _hex(o[5:], defined)
        elif o.startswith("fill="):
            c["fill"] = _hex(o[5:], defined)
        elif o.startswith("fill opacity=" if "fill" in c else "opacity="):
            c["opacity"] = _percent(o.split("=")[1])
        elif not _round_option(c, o):
            tips = _line_option(c, o) or tips
    _named_tips(c, tips)
    return c


def _edge(ln, defined):
    m = _DRAW_RE.match(ln)
    if not m:
        raise NotOurDialect(f"not a TikZ Studio edge: {ln}")
    opts, src, conn, how = m.groups()
    rest, label = ln[m.end():], None
    at = _EDGE_LABEL.match(rest)
    if at:
        if at[2] == "auto, swap":
            raise NotOurDialect("a text on the other side only")
        label, j = _group(rest, at.end())
        if not label:
            raise NotOurDialect("empty edge label")
        rest = rest[j:]
    label2 = _EDGE_LABEL.match(rest) if at else None
    if label2:
        if label2[1] != at[1] or label2[2] != PLACES.get(at[2], "auto, swap"):
            raise NotOurDialect("the two texts of a line sit at one place")
        text2, j = _group(rest, label2.end())
        if not text2:
            raise NotOurDialect("empty edge label")
        rest = rest[j:]
    t = _TARGET_RE.fullmatch(rest)
    if not t:
        raise NotOurDialect(f"unexpected edge ending: {rest!r}")
    e = {"from": src, "to": t.group(1)}
    if conn in ROUTES:
        e["route"] = conn
    for o in _split(how):
        f, _, v = o.partition("=")
        if f in ("bend left", "bend right") and re.fullmatch("[0-9]{1,3}", v):
            e["bend"] = int(v) if f == "bend left" else -int(v)
        elif f in ("out", "in"):
            e[f] = _signed(v)
        elif f == "looseness":
            e["loose"] = _pts(v + "pt")
        elif f[:5] == "loop " and not v:
            e["loop"] = f[5:]
        elif o != "loop":
            raise NotOurDialect(f"unknown option {o!r}")
    if how is not None and ("out" in e) != ("in" in e) or how is not None and e.get("bend") != 0 and way(e) != conn:
        raise NotOurDialect(f"not as we would write it: {conn}")
    tips, rounded = None, False
    for o in _split(opts):
        if o.startswith("draw="):
            e["color"] = _hex(o[5:], defined)
        elif o == "line cap=round":
            rounded = True
        elif o.startswith("opacity="):
            e["opacity"] = _percent(o[8:])
        elif re.match("shorten [<>]=", o):
            e["gapstart" if o[8] == "<" else "gapend"] = _pts(o[10:])
        elif _round_option(e, o):
            pass
        elif o == "double":
            e["double"] = True
        else:
            tips = _line_option(e, o) or tips
    _named_tips(e, tips)
    if e.get("double") and "arrow" in e and not tips:
        raise NotOurDialect("a double line needs the tip {Implies}")
    if label is not None:
        e["label"] = label
        if at[1]:
            e["pos"] = int(at[1].ljust(2, "0"))
        if at[2] in PLACES:
            e["place"] = at[2]
    if label2:
        e["label2"] = text2
    return e, rounded
