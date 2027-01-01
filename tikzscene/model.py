"""Scene model v1: canonical encodings and validation. Standard library only.

The Scene JSON is the single source of truth. serialize.py (E) and parse.py (D)
both take their encodings from this module, so the two cannot drift apart:

    E : Scene -> TikZ     serialize.to_tikz
    D : TikZ  -> Scene    parse.from_tikz        law:  D(E(m)) == m

D∘E = id only holds if every meaning has exactly one representation
(a canonical form). Here that means:
  * lengths are millimetres, TikZ orientation (y up), with at most two decimals;
    8.46 is the double nearest to 8.46, so a comparison with == is exact
  * colours are '#RRGGBB' in upper case
  * optional fields are omitted when they equal the TikZ default
"""
from __future__ import annotations

import math
import re
from pathlib import Path

VERSION = 1
SCHEMA_PATH = Path(__file__).with_name("scene.schema.json")
HEADER = r"% TikZ Studio v1 -- needs \usetikzlibrary{arrows.meta,shapes.geometric}"
BEGIN = r"\begin{tikzpicture}[>=Stealth]"
END = r"\end{tikzpicture}"

SHAPES = ("rectangle", "circle", "ellipse", "diamond", "point")   # rectangle = TikZ default
WIDTHS = ("ultra thin", "very thin", "semithick",   # "thin" = TikZ default,
          "thick", "very thick", "ultra thick")     # so it is never stored
ARROWS = ("->", "<-", "<->")                        # absent = plain line

TIPS = {                                            # absent = Stealth, our default
    "to": "To",
    "latex": "Latex",
    "twoheads": "To[] To[]",
    "hookleft": "Hooks[left]",
    "hookright": "Hooks[right]",
    "bar": "Bar",
    "tail": "To[reversed]",
    "triangle": "Triangle[open]",
    "dot": "Circle",
    "ring": "Circle[open]",
    "half": "To[left]",
}
LINE_WIDTH = {"ultra thin": 0.1, "very thin": 0.2, "thin": 0.4, "semithick": 0.6,
              "thick": 0.8, "very thick": 1.2, "ultra thick": 1.6}        # pt
ROUTES = ("-|", "|-")                               # absent = the straight way
LOOPS = {"above": (105, 75), "right": (15, -15), "below": (285, 255), "left": (195, 165)}   # out, in
DASHES = ("densely dashed", "dotted", "densely dotted", "dashdotted")   # `dashed` has its own field

XY_MAX = 500       # mm, |x| and |y|: a 1 m canvas, far beyond any page
SIZE_MIN = 0.1     # mm, minimum width / height
SIZE_MAX = 300
WIDTH = (0.05, 20) # pt, a line width that has no name
BEND_MAX = 90      # degrees
LOOSE = (0.1, 10)  # looseness of a bent edge; absent = 1, on a loop 8
RADIUS = (0.1, 60) # pt, of round corners; `true` = 4, the TikZ default
PLACES = {"above": "below", "below": "above", "left": "right", "right": "left"}      # of a label, and of the second one; absent = beside the line (auto)
GAP = (0.1, 60)   # pt between a node and the end of a line
SCALE = (0.2, 10)  # of a node with everything in it; absent = 1
OPACITY = (1, 99)  # percent; absent = not transparent
LABEL_MAX = 400    # characters
LINE_MAX = 120     # characters in one line of a label; TikZ overflows at some 16000pt
PAD_MAX = 40       # pt, inner sep; absent = 3.333pt, the TikZ default
ASPECT = (5, 50)   # tenths, width : height of a diamond around its text; absent = 10
POS = (5, 95)      # percent of the way from "from" to "to"; absent = 50, the middle

NAMED = {"#000000": "black", "#FFFFFF": "white"}    # unambiguous in xcolor
NAMED_INV = {name: hex6 for hex6, name in NAMED.items()}

NODE_KEYS = frozenset({"id", "shape", "x", "y", "minw", "minh", "pad", "draw", "fill",
                       "textcolor", "width", "dashed", "dash", "double", "rounded", "aspect", "rotate", "scale", "opacity", "label"})
EDGE_KEYS = frozenset({"from", "to", "arrow", "bend", "out", "in", "loose", "route", "rounded", "loop", "gapstart", "gapend", "opacity", "color", "width",
                       "dashed", "dash", "double", "starttip", "endtip", "label", "label2", "pos", "place"})

# A line through given places, open or closed; drawn behind the nodes. Tension 0: straight pieces.
# With `handles` each piece has its own: [x1, y1, x2, y2], or null for a straight one.
CURVE_KEYS = frozenset({"points", "handles", "rounded", "opacity", "closed", "tension", "draw", "fill", "width", "dashed", "dash", "arrow", "starttip", "endtip"})
CURVE_POINTS = 60
TENSION = (0, 20)  # tenths; absent = 7

_ID = re.compile(r"[a-z][a-z0-9]{0,15}")
_HEX = re.compile(r"#[0-9A-F]{6}")
_CNAME = re.compile(r"c([0-9A-F]{6})")
_CM = re.compile(r"(-?)([0-9]{1,6})(?:\.([0-9]{1,3})0*)?")
_PT = re.compile(r"([0-9]{1,6})(?:\.([0-9]{1,2})0*)?")
# Not only \n breaks a line: str.splitlines() also splits at \v, \f, \x85,
# U+2028 ..., so such a label would print but not parse back.
_NOT_IN_LABEL = re.compile("[\x00-\x1f\x7f-\x9f\u2028\u2029\ud800-\udfff]")


class SceneError(ValueError):
    """The scene is not a valid, canonical v1 scene. `.problems` lists why."""

    def __init__(self, problems):
        self.problems = list(problems)
        super().__init__("\n  ".join(["invalid scene:"] + self.problems))


# ------------------------------------------------------------------ encodings
def _hundredths(v) -> int:
    return round(abs(v) * 100)


def _from_hundredths(h: int):
    """846 -> 8.46, 800 -> 8. The division rounds correctly: the nearest double."""
    return h / 100 if h % 100 else h // 100


def mm_to_cm(v) -> str:
    """Exact: 238 -> '23.8', 240 -> '24', -5 -> '-0.5', 8.46 -> '0.846'."""
    q, r = divmod(_hundredths(v), 1000)
    return ("-" if v < 0 else "") + str(q) + (f".{r:03d}".rstrip("0") if r else "")


def pt_text(v) -> str:
    """3 -> '3', 0.65 -> '0.65'."""
    q, r = divmod(_hundredths(v), 100)
    return str(q) + (f".{r:02d}".rstrip("0") if r else "")


def signed(v) -> str:
    """An angle: -30.5 -> '-30.5'."""
    return "-" * (v < 0) + pt_text(v)


def pt_number(s: str):
    """Inverse of pt_text."""
    m = _PT.fullmatch(s)
    if not m:
        raise ValueError(f"{s!r} is not a number of points with at most two decimals")
    return _from_hundredths(int(m.group(1)) * 100 + int((m.group(2) or "").ljust(2, "0")))


def line_width_pt(o: dict) -> float:
    w = o.get("width", "thin")
    return LINE_WIDTH[w] if isinstance(w, str) else w


def cm_to_mm(s: str):
    """Inverse of mm_to_cm. Rejects anything finer than 0.01 mm.

    Reads the digits directly: Decimal() would also take '1e999999' (and
    overflow) and silently round very long fractions."""
    m = _CM.fullmatch(s)
    if not m:
        raise ValueError(f"{s!r} is not a length in cm with at most three decimals")
    v = _from_hundredths(int(m.group(2)) * 1000 + int((m.group(3) or "").ljust(3, "0")))
    return -v if m.group(1) else v


def percent(v: int) -> str:
    """30 -> '0.3', 5 -> '0.05'."""
    return "0." + f"{v:02d}".rstrip("0")


def color_name(hex6: str) -> str:
    """'#1F3A5F' -> 'c1F3A5F'; black and white keep their xcolor names."""
    return NAMED.get(hex6) or "c" + hex6[1:]


def color_hex(name: str) -> str:
    """Inverse of color_name."""
    if name in NAMED_INV:
        return NAMED_INV[name]
    m = _CNAME.fullmatch(name)
    if not m:
        raise ValueError(f"not a TikZ Studio colour name: {name!r}")
    return "#" + m.group(1)


# ------------------------------------------------------------- label syntax
def label_problems(s: str) -> list:
    """Checks a JSON Schema regex cannot do. Balanced braces form a Dyck
    language -- context-free, not regular -- so no `pattern` can express it.
    Also forbids characters that break a TikZ line: % comments out the
    closing '};', and a bare # or & is a TeX error inside a node."""
    probs, depth, i = [], 0, 0
    while i < len(s):
        c = s[i]
        if c == "\\":
            if i + 1 == len(s):
                return probs + ["ends with a lone backslash"]
            i += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth < 0:
                return probs + ["'}' without a matching '{'"]
        elif c in "%#&":
            probs.append(f"unescaped {c!r} (write \\{c})")
        i += 1
    if depth:
        probs.append("'{' without a matching '}'")
    return probs


# --------------------------------------------------------- curved-edge reach
# Found by compiling, not by reading the manual: TikZ's curve arithmetic
# overflows ("Dimension too large") once the two endpoints of a bent path
# differ by about 1024pt (~36 cm) on either axis. Straight edges are immune.
CURVE_LIMIT_PT = 1000          # safety margin under the empirical ~1024pt
PT_PER_MM = 72.27 / 25.4
_CHAR_PT = 10.5                # widest normal-size glyph ('W') is ~10.3pt
_SEP_PT = 3.3333               # TikZ inner sep
_LINE_PT = 12.0                # one line of normal-size text


_BIG = {"Large": 1.44, "LARGE": 1.73, "huge": 2.07, "Huge": 2.49}


def label_chars(label: str) -> float:
    """Width of the longest line in capital Ws, without font sizes. A \\parbox has its own width."""
    lines = re.sub(r"\\(?:Large|LARGE|huge|Huge|large|normalsize|small|footnotesize|scriptsize|tiny"
                   r"|bfseries|itshape|sffamily|ttfamily|centering)(?![A-Za-z]) ?", "", label).split("\\\\")
    w = max(len(re.sub(r"[{}$]", "", re.sub(r"\\(?:[A-Za-z]+ ?|.)", lambda m: "WWW" if len(m[0]) > 2 else "W", ln, flags=re.S)))
            for ln in lines)
    box = re.search(r"\\parbox\{([0-9]{1,3})mm\}", label)
    return min(w, int(box[1]) + 5) if box else w


def _big(label):
    return max([1, *(_BIG[m] for m in re.findall(r"\\(Large|LARGE|huge|Huge)(?![A-Za-z])", label))])


def node_extent_pt(n: dict) -> tuple:
    """Over-estimate of a node's (width, height) in pt.

    Sound for ordinary text: every character is charged as a capital W, and a
    command as three (\\sin, \\longrightarrow). Only the longest line counts.
    Explicit dimensions inside a label (\\hspace, \\rule, \\resizebox) can
    still exceed it -- the compiler is the oracle for those."""
    if n["shape"] == "point":
        return 0.0, 0.0
    sep = 2 * n.get("pad", _SEP_PT)
    w = label_chars(n.get("label", "")) * _big(n.get("label", "")) * _CHAR_PT + sep
    h = _LINE_PT + sep
    if n["shape"] == "ellipse":              # circumscribes the text box
        w, h = w * math.sqrt(2), h * math.sqrt(2)
    elif n["shape"] == "circle":             # diameter = text-box diagonal
        w = h = math.hypot(w, h)
    elif n["shape"] == "diamond":            # the text box touches all four sides
        a = n.get("aspect", 10) / 10
        w, h = w + a * h, h + w / a
    w = max(w, n.get("minw", 0) * PT_PER_MM)
    h = max(h, n.get("minh", 0) * PT_PER_MM)
    if n["shape"] == "circle":
        w = h = max(w, h)
    w, h = w * n.get("scale", 1), h * n.get("scale", 1)
    if "rotate" in n:
        w = h = math.hypot(w, h)
    edge = 1.25 * line_width_pt(n)           # line width + outer sep; 2pt for ultra thick
    return w + edge, h + edge


def curve_gap_pt(a: dict, b: dict) -> tuple:
    """Upper bound on |dx|, |dy| between the endpoints of a curve a -> b.
    Endpoints lie on the node borders, so each is within half an extent
    of its node's centre."""
    wa, ha = node_extent_pt(a)
    wb, hb = node_extent_pt(b)
    return (abs(a["x"] - b["x"]) * PT_PER_MM + (wa + wb) / 2,
            abs(a["y"] - b["y"]) * PT_PER_MM + (ha + hb) / 2)


def curve_span_pt(e: dict, a: dict, b: dict) -> float:
    """The same for the whole curve: its control points lie 0.4 * looseness
    times the gap away from the ends."""
    loose = e.get("loose", 8 if a is b else 1)
    return max(curve_gap_pt(a, b)) * max(1, 0.4 * loose if _is_num(loose) else 1)


# --------------------------------------------------------------- validation
def validate(scene) -> None:
    """Raise SceneError unless `scene` is a valid, canonical v1 scene.

    Layers, each catching what the one before cannot:
      1. shape   -- fields, types, ranges, enums   (= scene.schema.json)
      2. meaning -- unique ids, edges name real nodes, balanced labels,
                    curved edges within TikZ's reach
      3. TeX     -- the compiler itself; see tests/test_compile.py
    """
    if not isinstance(scene, dict) or set(scene) - {"curves"} != {"version", "nodes", "edges"}:
        raise SceneError(["scene must be an object with exactly: version, nodes, edges, and curves if there are any"])
    p = []
    if not (_is_int(scene["version"]) and scene["version"] == VERSION):
        p.append(f"version: must be {VERSION}")
    nodes, edges = scene["nodes"], scene["edges"]
    if not (isinstance(nodes, list) and isinstance(edges, list)):
        raise SceneError(p + ["nodes and edges must be arrays"])
    ids, good = set(), {}      # ids that exist / nodes that are well-formed
    for k, n in enumerate(nodes):
        _check_node(p, f"nodes[{k}]", n, ids, good)
    for k, e in enumerate(edges):
        _check_edge(p, f"edges[{k}]", e, ids, good)
    if "curves" in scene:
        if not (isinstance(scene["curves"], list) and scene["curves"]):
            raise SceneError(p + ["curves must be a non-empty array (omit it for none)"])
        for k, c in enumerate(scene["curves"]):
            _check_curve(p, f"curves[{k}]", c)
    if p:
        raise SceneError(p)


def _check_node(p, w, n, ids, good):
    if not _fields(p, w, n, NODE_KEYS, ("id", "shape", "x", "y")):
        return
    nid, ok = n["id"], True
    if not (isinstance(nid, str) and _ID.fullmatch(nid)):
        p.append(f"{w}.id: {nid!r} must match [a-z][a-z0-9]{{0,15}}")
        ok = False
    elif nid in ids:
        p.append(f"{w}.id: duplicate {nid!r}")
        ok = False
    else:
        ids.add(nid)           # report a bad field once, at its source --
    n_problems = len(p)        # not again on every edge that touches it
    if n["shape"] not in SHAPES:
        p.append(f"{w}.shape: one of {SHAPES}")
    if n["shape"] == "point" and len(n) > 4:
        p.append(f"{w}: a point has a name and a place, nothing else")
    for f in ("x", "y"):
        _num_in(p, f"{w}.{f}", n[f], -XY_MAX, XY_MAX)
    for f in ("minw", "minh"):
        if f in n:
            _num_in(p, f"{w}.{f}", n[f], SIZE_MIN, SIZE_MAX)
    if "pad" in n:
        _num_in(p, f"{w}.pad", n["pad"], 0, PAD_MAX)
    for f in ("draw", "fill"):
        if f in n:
            _colour(p, f"{w}.{f}", n[f])
    if "textcolor" in n:
        _colour(p, f"{w}.textcolor", n["textcolor"], default="#000000")
    _check_stroke(p, w, n)
    for f in ("width", "dashed", "dash", "double"):
        if f in n and "draw" not in n:
            p.append(f"{w}.{f}: needs 'draw' -- there is no border")
    _check_double(p, w, n)
    if "rotate" in n:
        _angle(p, f"{w}.rotate", n["rotate"])
        if n["rotate"] == 0:
            p.append(f"{w}.rotate: 0 is the default -- omit the field")
    if "scale" in n:
        _num_in(p, f"{w}.scale", n["scale"], *SCALE)
        if n["scale"] == 1:
            p.append(f"{w}.scale: 1 is the default -- omit the field")
    if "opacity" in n:
        _int_in(p, f"{w}.opacity", n["opacity"], *OPACITY)
        if "fill" not in n:
            p.append(f"{w}.opacity: needs 'fill' -- it is the fill that is transparent")
    if "rounded" in n:
        _radius(p, w, n)
        if n["shape"] != "rectangle":
            p.append(f"{w}.rounded: rectangles only")
    if "aspect" in n:
        _int_in(p, f"{w}.aspect", n["aspect"], *ASPECT)
        if n["aspect"] == 10:
            p.append(f"{w}.aspect: 10 is the TikZ default -- omit the field")
        if n["shape"] != "diamond":
            p.append(f"{w}.aspect: diamonds only")
    if "label" in n:
        _label(p, f"{w}.label", n["label"])
    if ok and len(p) == n_problems:          # geometry checks need a
        good[nid] = n                        # fully well-formed node


def _check_edge(p, w, e, ids, good):
    if not _fields(p, w, e, EDGE_KEYS, ("from", "to")):
        return
    ends_ok = True
    for f in ("from", "to"):
        if not (isinstance(e[f], str) and e[f] in ids):
            p.append(f"{w}.{f}: {e[f]!r} is not a node id")
            ends_ok = False
        elif e[f] not in good:
            ends_ok = False    # node already reported; skip geometry
    if e["from"] == e["to"]:
        ends_ok = False
        if "loop" not in e and "out" not in e:
            p.append(f"{w}.loop: a line from a node to itself needs a side: one of {tuple(LOOPS)}")
        for f in ("bend", "route", "label2"):
            if f in e:
                p.append(f"{w}.{f}: not on a loop")
        if "loop" in e and "out" in e:
            p.append(f"{w}.loop: a side, or the directions 'out' and 'in', not both")
    elif "loop" in e:
        p.append(f"{w}.loop: only from a node to itself")
    if "loop" in e and not (isinstance(e["loop"], str) and e["loop"] in LOOPS):
        p.append(f"{w}.loop: one of {tuple(LOOPS)}")
    if "route" in e:
        if e["route"] not in ROUTES:
            p.append(f"{w}.route: one of {ROUTES} (omit for the straight way)")
        if "bend" in e:
            p.append(f"{w}.route: not together with 'bend'")
    if "rounded" in e:
        _radius(p, w, e)
        if "route" not in e:
            p.append(f"{w}.rounded: needs 'route' -- there is no corner")
    if ("out" in e) != ("in" in e):
        p.append(f"{w}.out: 'out' and 'in' go together")
    for f in ("out", "in"):
        if f in e:
            _angle(p, f"{w}.{f}", e[f])
            for g in ("bend", "route"):
                if g in e:
                    p.append(f"{w}.{f}: not together with '{g}'")
    for f in ("gapstart", "gapend"):
        if f in e:
            _num_in(p, f"{w}.{f}", e[f], *GAP)
    if "loose" in e:
        _num_in(p, f"{w}.loose", e["loose"], *LOOSE)
        if not {"bend", "out", "loop"} & set(e):
            p.append(f"{w}.loose: needs a curve")
        if e["loose"] == (8 if e["from"] == e["to"] else 1):
            p.append(f"{w}.loose: {e['loose']} is the default here -- omit the field")
    if "opacity" in e:
        _int_in(p, f"{w}.opacity", e["opacity"], *OPACITY)
        if "label" in e:
            p.append(f"{w}.opacity: not with a label, which would fade, too")
    if ("out" in e or "loop" in e and "loose" in e) and ends_ok:
        gap = curve_span_pt(e, good[e["from"]], good[e["to"]])
        if gap > CURVE_LIMIT_PT:
            p.append(f"{w}.{'out' if 'out' in e else 'loose'}: the curve may span {gap:.0f}pt on one axis; TikZ overflows near 1024pt")
    if "arrow" in e and e["arrow"] not in ARROWS:
        p.append(f"{w}.arrow: one of {ARROWS} (omit for a plain line)")
    if "bend" in e:
        b = e["bend"]
        if not (_is_int(b) and 1 <= abs(b) <= BEND_MAX):
            p.append(f"{w}.bend: non-zero integer in [-{BEND_MAX}, {BEND_MAX}]"
                     " (omit for a straight edge)")
        elif ends_ok:
            gap = curve_span_pt(e, good[e["from"]], good[e["to"]])
            if gap > CURVE_LIMIT_PT:
                p.append(f"{w}.bend: the curve may span {gap:.0f}pt on one axis;"
                         f" TikZ overflows near 1024pt -- move the nodes closer"
                         " or make the edge straight")
    if "color" in e:
        _colour(p, f"{w}.color", e["color"], default="#000000")
    _check_line(p, w, e)
    if "label" in e:
        _label(p, f"{w}.label", e["label"])
    if "label2" in e:
        _label(p, f"{w}.label2", e["label2"])
        if "label" not in e:
            p.append(f"{w}.label2: needs 'label' -- it is the text on the other side")
    if "place" in e:
        if e["place"] not in [*PLACES]:
            p.append(f"{w}.place: one of {tuple(PLACES)} (omit for beside the line)")
        if "label" not in e:
            p.append(f"{w}.place: needs 'label'")
    if "pos" in e:
        _int_in(p, f"{w}.pos", e["pos"], *POS)
        if e["pos"] == 50:
            p.append(f"{w}.pos: 50 is the middle, the default -- omit the field")
        if "label" not in e:
            p.append(f"{w}.pos: needs 'label' -- it says where the label sits")


def _check_curve(p, w, c):
    if not _fields(p, w, c, CURVE_KEYS, ("points",)):
        return
    if "closed" in c and c["closed"] is not True:
        p.append(f"{w}.closed: store true or omit the field")
    least = 3 if "closed" in c else 2
    if not (isinstance(c["points"], list) and least <= len(c["points"]) <= CURVE_POINTS
            and all(isinstance(q, list) and len(q) == 2 and all(_is_num(v) and abs(v) <= XY_MAX for v in q) for q in c["points"])):
        p.append(f"{w}.points: {least} to {CURVE_POINTS} pairs of mm within {XY_MAX}, with at most two decimals")
    if "handles" in c:
        count = (len(c["points"]) - ("closed" not in c)) if isinstance(c["points"], list) else -1
        h = c["handles"]
        if not (isinstance(h, list) and len(h) == count and any(q is not None for q in h)
                and all(q is None or isinstance(q, list) and len(q) == 4 and all(_is_num(v) and abs(v) <= XY_MAX for v in q) for q in h)):
            p.append(f"{w}.handles: for each piece null or four mm (x1, y1, x2, y2) within {XY_MAX}; not null for all of them")
        for f in ("tension", "rounded"):
            if f in c:
                p.append(f"{w}.{f}: not together with 'handles'")
    if "rounded" in c:
        _radius(p, w, c)
        if c.get("tension") != 0:
            p.append(f"{w}.rounded: needs tension 0 -- a smooth line has no corners")
    if "opacity" in c:
        _int_in(p, f"{w}.opacity", c["opacity"], *OPACITY)
    if "tension" in c:
        _num_in(p, f"{w}.tension", c["tension"], *TENSION)
        if c["tension"] == 7:
            p.append(f"{w}.tension: 7 is the default -- omit the field")
    for f in ("draw", "fill"):
        if f in c:
            _colour(p, f"{w}.{f}", c[f])
    if "draw" not in c:
        for f in ("width", "dashed", "dash", "arrow"):
            if f in c:
                p.append(f"{w}.{f}: needs 'draw' -- there is no line")
        if "fill" not in c:
            p.append(f"{w}: needs 'draw' or 'fill'")
    if "arrow" in c and "closed" in c:
        p.append(f"{w}.arrow: a closed line has no ends")
    if "arrow" in c and c["arrow"] not in ARROWS:
        p.append(f"{w}.arrow: one of {ARROWS} (omit for a plain line)")
    _check_line(p, w, c)


def _check_stroke(p, w, e):
    """What a line, a curve and a border share."""
    if "width" in e and e["width"] not in WIDTHS:
        if not (_is_num(e["width"]) and WIDTH[0] <= e["width"] <= WIDTH[1]):
            p.append(f"{w}.width: one of {WIDTHS}, or pt from {WIDTH[0]} to {WIDTH[1]} with at most two decimals")
        elif e["width"] in LINE_WIDTH.values():
            p.append(f"{w}.width: {e['width']}pt has a name in TikZ -- use it, or omit the field for thin")
    if "dashed" in e and e["dashed"] is not True:
        p.append(f"{w}.dashed: store true or omit the field")
    if "dash" in e:
        if e["dash"] not in DASHES:
            p.append(f"{w}.dash: one of {DASHES}")
        if "dashed" in e:
            p.append(f"{w}.dash: not together with 'dashed'")


def _check_double(p, w, e):
    if "double" in e:
        if e["double"] is not True:
            p.append(f"{w}.double: store true or omit the field")
        for f in ("dashed", "dash", "starttip", "endtip"):
            if f in e:
                p.append(f"{w}.double: not together with '{f}'")


def _check_line(p, w, e):
    _check_stroke(p, w, e)
    _check_double(p, w, e)
    for f, with_it in (("starttip", ("<-", "<->")), ("endtip", ("->", "<->"))):
        if f in e:
            if not (isinstance(e[f], str) and e[f] in TIPS):
                p.append(f"{w}.{f}: one of {tuple(TIPS)} (omit for Stealth)")
            if e.get("arrow") not in with_it:
                p.append(f"{w}.{f}: 'arrow' has no tip at this end")


def _radius(p, w, o):
    if o["rounded"] is not True:
        _num_in(p, f"{w}.rounded", o["rounded"], *RADIUS)
        if o["rounded"] == 4:
            p.append(f"{w}.rounded: 4pt is the default -- store true")


def _angle(p, w, v):
    _num_in(p, w, v, -180, 180)
    if v == -180:
        p.append(f"{w}: -180 is 180")


def _fields(p, w, obj, allowed, required):
    if not isinstance(obj, dict):
        p.append(f"{w}: must be an object")
        return False
    extra = sorted(set(obj) - allowed)
    if extra:
        p.append(f"{w}: unknown field(s) {extra}")
    missing = [f for f in required if f not in obj]
    if missing:
        p.append(f"{w}: missing {missing}")
        return False
    return True


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v):
    """An integer, or a number with one or two decimals. Not 3.0: that is 3."""
    return _is_int(v) or isinstance(v, float) and abs(v) < 1e6 and v == round(v, 2) and v != int(v)


def _num_in(p, w, v, lo, hi):
    if not _is_num(v):
        p.append(f"{w}: must be a number with at most two decimals, got {v!r}")
    elif not lo <= v <= hi:
        p.append(f"{w}: {v} is outside [{lo}, {hi}]")


def _int_in(p, w, v, lo, hi):
    if not _is_int(v):
        p.append(f"{w}: must be a JSON integer, got {v!r}")
    elif not lo <= v <= hi:
        p.append(f"{w}: {v} is outside [{lo}, {hi}]")


def _colour(p, w, v, default=None):
    if not (isinstance(v, str) and _HEX.fullmatch(v)):
        p.append(f"{w}: {v!r} must be '#RRGGBB' in upper case")
    elif v == default:
        p.append(f"{w}: {v} is the TikZ default -- omit the field")


def _label(p, w, v):
    if not isinstance(v, str) or not v:
        p.append(f"{w}: must be a non-empty string (omit the field for none)")
        return
    if len(v) > LABEL_MAX:
        p.append(f"{w}: longer than {LABEL_MAX} characters")
    elif label_chars(v) > LINE_MAX:
        p.append(f"{w}: a line has more than {LINE_MAX} characters; break it with \\\\ inside a tabular")
    if _NOT_IN_LABEL.search(v):
        p.append(f"{w}: no line breaks, tabs or control characters")
    p.extend(f"{w}: {q}" for q in label_problems(v))
