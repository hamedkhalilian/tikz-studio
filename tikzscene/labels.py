"""Label texts as TeX sets them, for labels the browser cannot set itself.

typeset([(label, colour, background), ...]) -> one dict (or None) per label:
  w, h, d            width, height and depth of the text in pt: what TikZ sees
  png                the picture on its background
  x, y, pw, ph       where that picture lies: its left and top edge seen from the
                     start of the base line (y up), and its size, all in pt

All labels go on one page, one under the other. If the page does not compile,
halves are tried, so that one broken label does not cost the others."""
from __future__ import annotations

import math
import re
from collections import OrderedDict
from threading import Lock

from .model import label_problems
from .render import Image, RenderError, compile_tex, rasterize, to_png

MAX_LABELS = 24                # per call
DPI = 288
_PX = DPI / 72.27              # pixels per pt
_MARGIN = 0.6                  # pt; slanted letters lean out of their box
_CACHE_ITEMS = 600
_cache, _lock = OrderedDict(), Lock()

_HEAD = r"""\documentclass{article}
\usepackage{tikz}
\usetikzlibrary{arrows.meta,shapes.geometric}
\usepackage{amsmath,amssymb,bm,mathrsfs}
\pdfobjcompresslevel0 \begin{document}\makeatletter
\newbox\tzpage \newbox\tzlabel \def\tzsizes{}\newdimen\tzwd
\long\def\tzput#1#2#3{\setbox\tzlabel\hbox{\normalfont\normalsize\color[HTML]{#1}\ignorespaces#3\unskip}%
  \xdef\tzsizes{\tzsizes\the\wd\tzlabel|\the\ht\tzlabel|\the\dp\tzlabel/}\tzwd\wd\tzlabel \advance\tzwd by 1.2pt
  \setbox\tzpage\vbox{\offinterlineskip\unvbox\tzpage\hbox{\rlap{\color[HTML]{#2}%
    \vrule width\tzwd height\dimexpr\ht\tzlabel+.6pt\relax depth\dimexpr\dp\tzlabel+.6pt\relax}\kern.6pt\box\tzlabel\kern.6pt}}}
"""
_TAIL = r"""\immediate\pdfobj{(TZL<\tzsizes>)}\pdfrefobj\pdflastobj
\pdfhorigin0pt \pdfvorigin0pt \pdfpagewidth\wd\tzpage \pdfpageheight\dimexpr\ht\tzpage+\dp\tzpage\relax
\hoffset0pt \voffset0pt \shipout\box\tzpage
\end{document}
"""


def typeset(items) -> list:
    items = [(label, colour.lstrip("#"), back.lstrip("#")) for label, colour, back in items]
    with _lock:
        known = {k: _cache[k] for k in items if k in _cache}
    todo = [k for k in dict.fromkeys(items) if k not in known]
    fresh = dict(zip(todo, _batch(todo))) if todo else {}
    with _lock:
        _cache.update(fresh)
        while len(_cache) > _CACHE_ITEMS:
            _cache.popitem(last=False)
    return [known[k] if k in known else fresh[k] for k in items]


def _batch(items):
    items = list(items)
    bad = [bool(label_problems(label)) for label, _, _ in items]
    if any(bad):                           # unbalanced braces would spoil the others
        rest = iter(_batch([k for k, b in zip(items, bad) if not b]) if not all(bad) else [])
        return [None if b else next(rest) for b in bad]
    try:
        return _page(items)
    except RenderError as exc:
        if len(items) == 1 or exc.kind not in ("tex", "timeout", "too_large"):
            return [None] * len(items)
        half = len(items) // 2
        return _batch(items[:half]) + _batch(items[half:])


def _page(items):
    pdf = compile_tex(_HEAD + "\n".join(rf"\tzput{{{c}}}{{{b}}}{{{label}}}" for label, c, b in items)
                      + "\n" + _TAIL)
    found = re.search(rb"\(TZL<([-0-9.pt|/]*)>\)", pdf)
    sizes = [tuple(float(v[:-2]) for v in row.split("|"))
             for row in found[1].decode().split("/") if row] if found else []
    if len(sizes) != len(items):
        raise RenderError("tex", "the labels could not be measured")
    image, out, top = rasterize(pdf, DPI), [], 0.0
    for w, h, d in sizes:
        height = h + d + 2 * _MARGIN
        # whole pixels inside the row; where they lie is told exactly
        a, b = math.ceil(top * _PX), min(image.height, math.floor((top + height) * _PX))
        c = min(image.width, math.floor((w + 2 * _MARGIN) * _PX))
        if b <= a or c <= 0:
            out.append(None)
        else:
            row = 3 * image.width
            data = b"".join(image.data[y * row:y * row + 3 * c] for y in range(a, b))
            out.append({"w": w, "h": h, "d": d, "png": to_png(Image(c, b - a, data)), "x": -_MARGIN,
                        "y": top + _MARGIN + h - a / _PX, "pw": c / _PX, "ph": (b - a) / _PX})
        top += height
    return out
