"""Scene model v1: canonical encodings and validation. Standard library only.

The Scene JSON is the single source of truth. serialize.py (E) and parse.py (D)
both take their encodings from this module, so the two cannot drift apart:

    E : Scene -> TikZ     serialize.to_tikz
    D : TikZ  -> Scene    parse.from_tikz        law:  D(E(m)) == m

D∘E = id only holds if every meaning has exactly one representation
(a canonical form). Here that means:
  * lengths are integer millimetres, TikZ orientation (y up) -- no floats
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
DASHES = ("densely dashed", "dotted", "densely dotted", "dashdotted")   # `dashed` has its own field

XY_MAX = 500       # mm, |x| and |y|: a 1 m canvas, far beyond any page
SIZE_MAX = 300     # mm, minimum width / height
BEND_MAX = 90      # degrees
LABEL_MAX = 400    # characters
LINE_MAX = 120     # characters in one line of a label; TikZ overflows at some 16000pt
PAD_MAX = 40       # pt, inner sep; absent = 3.333pt, the TikZ default
ASPECT = (5, 50)   # tenths, width : height of a diamond around its text; absent = 10
POS = (5, 95)      # percent of the way from "from" to "to"; absent = 50, the middle

NAMED = {"#000000": "black", "#FFFFFF": "white"}    # unambiguous in xcolor
NAMED_INV = {name: hex6 for hex6, name in NAMED.items()}

NODE_KEYS = frozenset({"id", "shape", "x", "y", "minw", "minh", "pad", "draw", "fill",
                       "textcolor", "width", "rounded", "aspect", "label"})
EDGE_KEYS = frozenset({"from", "to", "arrow", "bend", "color", "width",
                       "dashed", "dash", "double", "starttip", "endtip", "label", "label2", "pos"})

# A smooth line through given places, open or closed; drawn behind the nodes.
CURVE_KEYS = frozenset({"points", "closed", "tension", "draw", "fill", "width", "dashed", "dash", "arrow", "starttip", "endtip"})
CURVE_POINTS = 60
TENSION = (0, 20)  # tenths; absent = 7

_ID = re.compile(r"[a-z][a-z0-9]{0,15}")
_HEX = re.compile(r"#[0-9A-F]{6}")
_CNAME = re.compile(r"c([0-9A-F]{6})")
_CM = re.compile(r"(-?)([0-9]{1,6})(?:\.([0-9])0*)?")
# Not only \n breaks a line: str.splitlines() also splits at \v, \f, \x85,
# U+2028 ..., so such a label would print but not parse back.
_NOT_IN_LABEL = re.compile("[\x00-\x1f\x7f-\x9f\u2028\u2029\ud800-\udfff]")


class SceneError(ValueError):
    """The scene is not a valid, canonical v1 scene. `.problems` lists why."""

    def __init__(self, problems):
        self.problems = list(problems)
        super().__init__("\n  ".join(["invalid scene:"] + self.problems))


# ------------------------------------------------------------------ encodings
def mm_to_cm(v: int) -> str:
    """Exact: 238 -> '23.8', 240 -> '24', -5 -> '-0.5'. No floats involved."""
    q, r = divmod(abs(v), 10)
    return ("-" if v < 0 else "") + str(q) + (f".{r}" if r else "")


def cm_to_mm(s: str) -> int:
    """Inverse of mm_to_cm. Rejects anything finer than 1 mm.

    Reads the digits directly: Decimal() would also take '1e999999' (and
    overflow) and silently round very long fractions."""
    m = _CM.fullmatch(s)
    if not m:
        raise ValueError(f"{s!r} is not a whole number of millimetres, written in cm")
    v = int(m.group(2)) * 10 + int(m.group(3) or 0)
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
_EDGE_PT = 2.0                 # line width + outer sep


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
    return w + _EDGE_PT, h + _EDGE_PT


def curve_gap_pt(a: dict, b: dict) -> tuple:
    """Upper bound on |dx|, |dy| between the endpoints of a curve a -> b.
    Endpoints lie on the node borders, so each is within half an extent
    of its node's centre."""
    wa, ha = node_extent_pt(a)
    wb, hb = node_extent_pt(b)
    return (abs(a["x"] - b["x"]) * PT_PER_MM + (wa + wb) / 2,
            abs(a["y"] - b["y"]) * PT_PER_MM + (ha + hb) / 2)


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
        _int_in(p, f"{w}.{f}", n[f], -XY_MAX, XY_MAX)
    for f in ("minw", "minh"):
        if f in n:
            _int_in(p, f"{w}.{f}", n[f], 1, SIZE_MAX)
    if "pad" in n:
        _int_in(p, f"{w}.pad", n["pad"], 0, PAD_MAX)
    for f in ("draw", "fill"):
        if f in n:
            _colour(p, f"{w}.{f}", n[f])
    if "textcolor" in n:
        _colour(p, f"{w}.textcolor", n["textcolor"], default="#000000")
    if "width" in n:
        if n["width"] not in WIDTHS:
            p.append(f"{w}.width: one of {WIDTHS}")
        if "draw" not in n:
            p.append(f"{w}.width: needs 'draw' -- no border, nothing to thicken")
    if "rounded" in n:
        if n["rounded"] is not True:
            p.append(f"{w}.rounded: store true or omit the field")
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
        p.append(f"{w}: self-loops are not supported in v1")
        ends_ok = False
    if "arrow" in e and e["arrow"] not in ARROWS:
        p.append(f"{w}.arrow: one of {ARROWS} (omit for a plain line)")
    if "bend" in e:
        b = e["bend"]
        if not (_is_int(b) and 1 <= abs(b) <= BEND_MAX):
            p.append(f"{w}.bend: non-zero integer in [-{BEND_MAX}, {BEND_MAX}]"
                     " (omit for a straight edge)")
        elif ends_ok:
            gx, gy = curve_gap_pt(good[e["from"]], good[e["to"]])
            if max(gx, gy) > CURVE_LIMIT_PT:
                p.append(f"{w}.bend: the curve may span {max(gx, gy):.0f}pt on one axis;"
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
            and all(isinstance(q, list) and len(q) == 2 and all(_is_int(v) and abs(v) <= XY_MAX for v in q) for q in c["points"])):
        p.append(f"{w}.points: {least} to {CURVE_POINTS} pairs of whole mm within {XY_MAX}")
    if "tension" in c:
        _int_in(p, f"{w}.tension", c["tension"], *TENSION)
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


def _check_line(p, w, e):
    if "width" in e and e["width"] not in WIDTHS:
        p.append(f"{w}.width: one of {WIDTHS}")
    if "dashed" in e and e["dashed"] is not True:
        p.append(f"{w}.dashed: store true or omit the field")
    if "dash" in e:
        if e["dash"] not in DASHES:
            p.append(f"{w}.dash: one of {DASHES}")
        if "dashed" in e:
            p.append(f"{w}.dash: not together with 'dashed'")
    if "double" in e:
        if e["double"] is not True:
            p.append(f"{w}.double: store true or omit the field")
        for f in ("dashed", "dash", "starttip", "endtip"):
            if f in e:
                p.append(f"{w}.double: not together with '{f}'")
    for f, with_it in (("starttip", ("<-", "<->")), ("endtip", ("->", "<->"))):
        if f in e:
            if not (isinstance(e[f], str) and e[f] in TIPS):
                p.append(f"{w}.{f}: one of {tuple(TIPS)} (omit for Stealth)")
            if e.get("arrow") not in with_it:
                p.append(f"{w}.{f}: 'arrow' has no tip at this end")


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
