"""Step 4: the judge is sound, and generous only where it must be.

A labelled corpus of real renderings. Four pictures with crooked coordinates;
for each, variants that must come out as "matched" (rounding to 1 mm,
translation) and variants that must not (one thing wrong, *on top of* the
rounding, which is how a wrong candidate looks in practice).
All variants are compiled in one pdflatex run per picture.
"""
import copy
import os
import shutil
import subprocess
import time
import unittest
from pathlib import Path

from tikzscene import render
from tikzscene.oracle import compare, overlay
from tikzscene.render import Image, compile_tex, normalise_source

HAVE_TEX = bool(shutil.which(os.environ.get("TIKZ_PDFLATEX") or "pdflatex")
                and shutil.which(os.environ.get("TIKZ_PDFTOPPM") or "pdftoppm"))
EMPTY = "\\begin{tikzpicture}\\end{tikzpicture}"


# ---------------------------------------------------------------- the pictures
def node(x, y, label, style="draw", w=None, h=None):
    return {"x": x, "y": y, "label": label, "style": style, "w": w, "h": h}


def edge(a, b, style="->", label="", bend=0, dashed=False):
    return {"a": a, "b": b, "style": style, "label": label, "bend": bend, "dashed": dashed}


FLOWCHART = {
    "nodes": [node(.03, .04, "Start", "draw,ellipse,fill=green!20", 1.93, .87),
              node(.04, -2.03, "Compute $\\Delta r$", "draw,fill=blue!15,thick", 3.12, .92),
              node(.02, -4.27, "ok?", "draw,circle,fill=yellow!30", 1.28),
              node(4.36, -4.24, "Reject", "draw=red,fill=red!20,rounded corners", 1.87, .83),
              node(4.43, -1.97, "Report", "draw,fill=gray!20", 2.06, .94)],
    "edges": [edge(0, 1), edge(1, 2, "->,thick"), edge(2, 3, "->,draw=red", "no"),
              edge(2, 4, "->", "yes", bend=-23), edge(3, 4, "<->", "", dashed=True)],
    "wrong": {"edge": 1, "label": (1, "Compute $\\Delta s$"), "edge label": (2, "na"), "arrow": 0,
              "dash": 0, "move": 3, "fill": 4, "line": 2, "bend": 3, "node": 4}}

AUTOMATON = {       # thin lines and the default arrow tip: the least ink there is
    "nodes": [node(.02, .03, "$q_0$", "draw,circle"), node(2.86, 1.24, "$q_1$", "draw,circle"),
              node(2.83, -1.27, "$q_2$", "draw,circle"), node(5.68, .04, "$q_3$", "draw,circle,double")],
    "edges": [edge(0, 1, "->", "a", bend=21), edge(0, 2, "->", "b"), edge(1, 3, "->", "b", bend=22),
              edge(2, 3, "->", "a", bend=-24), edge(1, 2, "<->", "", dashed=True)],
    "wrong": {"edge": 1, "label": (1, "$q_7$"), "edge label": (3, "o"), "arrow": 0, "dash": 1,
              "move": 2, "fill": None, "line": 3, "bend": 2, "node": 3}}

LATTICE = {         # large: one wrong letter is 0.1 % of the ink
    "nodes": [node(1.62 * i + .037 * j, -1.38 * j + .029 * i, "abcdefghijklmnopqrstuvwxyzABCD"[6 * j + i],
                   "draw,fill=orange!25" if (i + j) % 3 else "draw,thick", .84, .57)
              for j in range(5) for i in range(6)],
    "edges": [edge(6 * j + i, 6 * j + i + 1) for j in range(5) for i in range(5)]
    + [edge(6 * j + i, 6 * j + i + 6, "-", dashed=i == 2) for j in range(4) for i in range(6)],
    "wrong": {"edge": 30, "label": (14, "p"), "edge label": None, "arrow": 7, "dash": 40, "move": 20,
              "fill": 14, "line": 12, "bend": None, "node": 22}}

DIAGRAM = {         # bare text, no borders, Stealth-like tips in colour
    "nodes": [node(.04, .02, "$A$", ""), node(3.13, .03, "$B\\times C$", ""),
              node(.03, -2.24, "$X$", ""), node(3.14, -2.21, "$Y$", "")],
    "edges": [edge(0, 1, "->,>=stealth", "$f$"), edge(2, 3, "->,>=stealth", "$g$"),
              edge(0, 2, "->,>=stealth,blue", "$u$"), edge(1, 3, "->,>=stealth,blue", "$v$"),
              edge(0, 3, "->,>=stealth", "", dashed=True)],
    "wrong": {"edge": 4, "label": (2, "$Z$"), "edge label": (3, "$w$"), "arrow": 1, "dash": 2,
              "move": 1, "fill": None, "line": 0, "bend": None, "node": 1}}

PICTURES = {"flowchart": FLOWCHART, "automaton": AUTOMATON, "lattice": LATTICE, "diagram": DIAGRAM}


def tikz(p):
    out = ["\\begin{tikzpicture}"]
    for i, n in enumerate(p["nodes"]):
        if n:
            size = "".join(f",minimum {k}={n[v]:.3f}cm" for k, v in (("width", "w"), ("height", "h")) if n[v])
            out.append(f"\\node[{n['style']}{size}] (n{i}) at ({n['x']:.3f},{n['y']:.3f}) {{{n['label']}}};")
    for e in p["edges"]:
        if e and p["nodes"][e["a"]] and p["nodes"][e["b"]]:
            label = f" node[midway,auto] {{{e['label']}}}" if e["label"] else ""
            out.append(f"\\draw[{e['style']}{',dashed' if e['dashed'] else ''}] (n{e['a']}) "
                       f"to[bend left={e['bend']}]{label} (n{e['b']});")
    return "\n".join(out + ["\\end{tikzpicture}"])


# ---------------------------------------------------------------- the variants
def changed(p, *steps):
    p = copy.deepcopy(p)
    for step in steps:
        step(p)
    return p


def round_positions(p):
    for n in filter(None, p["nodes"]):
        n["x"], n["y"] = round(n["x"], 1), round(n["y"], 1)


def round_sizes(p):
    for n in filter(None, p["nodes"]):
        n["w"], n["h"] = n["w"] and round(n["w"], 1), n["h"] and round(n["h"], 1)


def translate(p):
    for n in p["nodes"]:
        n["x"], n["y"] = n["x"] + 3.137, n["y"] - 1.713


GOOD = {"identical": (), "positions rounded": (round_positions,), "sizes rounded": (round_sizes,),
        "all rounded": (round_positions, round_sizes), "translated": (translate,),
        "translated and rounded": (translate, round_positions, round_sizes)}


def bad_variants(p):
    """{name: step}. `wrong` names the victims."""
    w = p["wrong"]

    def put(kind, k, **new):
        return lambda q: q[kind][k].update(new)

    def drop(kind, k):
        return lambda q: q[kind].__setitem__(k, None)
    style = p["edges"][w["arrow"]]["style"]
    turned = style.replace("->", "<-", 1)
    a, b = p["edges"][w["line"]]["style"], p["nodes"][w["move"]]
    out = {
        "edge missing": drop("edges", w["edge"]),
        "node missing": drop("nodes", w["node"]),
        "label changed": put("nodes", w["label"][0], label=w["label"][1]),
        "arrow reversed": put("edges", w["arrow"], style=turned),
        "arrow missing": put("edges", w["arrow"], style=style.replace("->", "-", 1)),
        "dashed or solid": put("edges", w["dash"], dashed=not p["edges"][w["dash"]]["dashed"]),
        "moved 5 mm right": put("nodes", w["move"], x=b["x"] + .5),
        "moved 5 mm down": put("nodes", w["move"], y=b["y"] - .5),
        "line colour": put("edges", w["line"], style=a + (",draw=blue" if "red" in a else ",draw=red"))}
    if w["edge label"]:
        k, text = w["edge label"]
        out["edge label changed"] = put("edges", k, label=text)
        out["edge label missing"] = put("edges", k, label="")
    if w["fill"] is not None:
        old = p["nodes"][w["fill"]]["style"]
        out["fill colour"] = put("nodes", w["fill"], style=old + ",fill=cyan!30")
        out["fill missing"] = put("nodes", w["fill"], style=old + ",fill=none")
    if w["bend"] is not None:
        out["bent the other way"] = put("edges", w["bend"], bend=-p["edges"][w["bend"]]["bend"])
        out["straight, not bent"] = put("edges", w["bend"], bend=0)
    return out


def render_all(sources):
    """{name: tikz} -> {name: Image}, with one TeX run: one page per picture."""
    document = normalise_source(EMPTY).replace(EMPTY, "\n".join(sources.values()))
    with render._Box() as box:
        Path(box, "all.pdf").write_bytes(compile_tex(document, 120))
        subprocess.run([render._tool("TIKZ_PDFTOPPM", "pdftoppm"), "-r", "100", "all.pdf", "p"],
                       cwd=box, check=True)
        pages = sorted(Path(box).glob("p*.ppm"))
        assert len(pages) == len(sources)
        return {name: Image(*render._read_ppm(f.read_bytes())) for name, f in zip(sources, pages)}


@unittest.skipUnless(HAVE_TEX, "needs pdflatex and pdftoppm")
class Corpus(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.images = {}
        for name, p in PICTURES.items():
            sources = {("good", k): tikz(changed(p, *steps)) for k, steps in GOOD.items()}
            sources.update({("bad", k): tikz(changed(p, step, round_positions, round_sizes))
                            for k, step in bad_variants(p).items()})
            sources["original"] = tikz(p)
            cls.images[name] = render_all(sources)

    def verdicts(self, kind):
        return [(name, key[1], compare(images["original"], image))
                for name, images in self.images.items()
                for key, image in images.items() if key[0] == kind]

    def test_rounding_and_translation_match(self):
        for name, variant, d in self.verdicts("good"):
            with self.subTest(picture=name, variant=variant):
                self.assertEqual((d.verdict, d.score, d.hint), ("matched", 0.0, ""), d)

    def test_wrong_pictures_never_match(self):
        for name, variant, d in self.verdicts("bad"):
            with self.subTest(picture=name, variant=variant):
                self.assertIn(d.verdict, ("approximate", "different"), d)
                self.assertGreater(d.score, 0)
                self.assertTrue(d.hint)
                if variant in ("node missing", "edge missing", "bent the other way",
                               "moved 5 mm right", "moved 5 mm down"):
                    self.assertEqual(d.verdict, "different", d)
                if variant in ("label changed", "arrow reversed", "arrow missing", "dashed or solid"):
                    self.assertEqual(d.verdict, "approximate", d)

    def test_one_letter_on_any_fill_and_in_any_colour(self):
        """White on dark, dark on pale, coloured on white: always a word."""
        styles = ("fill=blue!40!black,text=white", "fill=brown,text=white", "draw,fill=gray!20",
                  "draw,fill=yellow!30", "text=red!60!black", "text=blue")
        words = {"Start": "Stort", "y": "v", "model": "nodel", "Reject": "Repect"}
        def pic(style, word, x):
            return tikz({"nodes": [node(x, 0, word, style, 2.4, .8)], "edges": []})
        sources = {(st, w, k): pic(st, *v) for st in styles for w, new in words.items()
                   for k, v in {"original": (w, .03), "rounded": (w, 0), "wrong": (new, 0)}.items()}
        images = render_all(sources)
        for style in styles:
            for word in words:
                with self.subTest(style=style, word=word):
                    original, rounded, wrong = (images[style, word, k] for k in ("original", "rounded", "wrong"))
                    self.assertEqual(compare(original, rounded).verdict, "matched")
                    self.assertEqual(compare(original, wrong).verdict, "approximate")

    def test_pale_words(self):
        """Another word, no word, or the same in black: never the same picture."""
        def pic(style, word, x):
            return tikz({"nodes": [node(0, 0, "Risk", "draw", 2.4, .8), node(x, -.9, word, style)], "edges": []})
        styles = ("text=gray!40", "text=orange!60", "text=blue!30")
        kinds = {"original": ("Draft", .03, 0), "rounded": ("Draft", 0, 0), "other": ("Wrong", 0, 0), "none": ("", 0, 0),
                 "black": ("Draft", 0, 1)}
        images = render_all({(st, k): pic("" if plain else st, w, x) for st in styles for k, (w, x, plain) in kinds.items()})
        for style in styles:
            for kind in kinds:
                with self.subTest(style=style, kind=kind):
                    verdict = compare(images[style, "original"], images[style, kind]).verdict
                    self.assertEqual(verdict == "matched", kind in ("original", "rounded"), verdict)

    def test_symmetric(self):
        images = self.images["flowchart"]
        a, b = images["original"], images["bad", "edge missing"]
        self.assertEqual(compare(b, a).verdict, "different")
        self.assertIn("does not have", compare(b, a).hint)

    def test_hints_name_place_and_kind(self):
        def hint(name, variant):
            return compare(self.images[name]["original"], self.images[name]["bad", variant]).hint
        self.assertRegex(hint("flowchart", "node missing"), "missing at the (top |)right")
        self.assertRegex(hint("lattice", "label changed"), "differently .* at the (left|centre)")
        self.assertRegex(hint("flowchart", "fill colour"),
                         "fill colour at the (top |)right .* about #E5E5E5, not #B3E6FA")
        self.assertRegex(hint("diagram", "edge missing"), "missing at the centre")


def canvas(w, h, *boxes, background=(255, 255, 255)):
    data = bytearray(bytes(background) * (w * h))
    for x0, y0, x1, y1, colour in boxes:
        for y in range(y0, y1):
            data[3 * (y * w + x0):3 * (y * w + x1)] = bytes(colour) * (x1 - x0)
    return Image(w, h, bytes(data))


class Synthetic(unittest.TestCase):
    BLACK = (0, 0, 0)

    def test_blank_pictures(self):
        blank, dot = canvas(30, 20), canvas(30, 20, (5, 5, 20, 12, self.BLACK))
        self.assertEqual(compare(blank, canvas(9, 9)).verdict, "matched")
        for pair in ((blank, dot), (dot, blank)):
            d = compare(*pair)
            self.assertEqual((d.verdict, d.score), ("different", 1.0))
            self.assertIn("blank", d.hint)

    def test_offset_and_margins_do_not_matter(self):
        a = canvas(200, 100, (10, 10, 60, 40, self.BLACK), (100, 50, 180, 90, (200, 0, 0)))
        b = canvas(260, 170, (50, 70, 100, 100, self.BLACK), (140, 110, 220, 150, (200, 0, 0)))
        self.assertEqual(compare(a, b).verdict, "matched")

    def test_tiny_pictures(self):
        a, b = canvas(30, 30, (9, 9, 15, 10, self.BLACK)), canvas(30, 30, (9, 9, 10, 15, self.BLACK))
        self.assertEqual(compare(a, a).verdict, "matched")
        self.assertNotEqual(compare(a, b).verdict, "matched")

    def test_scaled_picture(self):
        d = compare(canvas(200, 200, (10, 10, 60, 60, self.BLACK), (110, 110, 160, 160, self.BLACK)),
                    canvas(400, 400, (10, 10, 110, 110, self.BLACK), (210, 210, 310, 310, self.BLACK)))
        self.assertEqual(d.verdict, "different")
        self.assertIn("0.50 times as wide", d.hint)

    def test_pale_fill(self):
        """10 % blue on white is no ink by any threshold, yet it is a fill."""
        frame = (10, 10, 150, 90, self.BLACK)
        for colour in ((230, 230, 255), (255, 255, 240)):
            a = canvas(200, 100, frame, (12, 12, 148, 88, (255, 255, 255)))
            b = canvas(200, 100, frame, (12, 12, 148, 88, colour))
            self.assertEqual(compare(a, b).verdict, "approximate")
            self.assertIn("fill colour", compare(a, b).hint)

    def test_faint_ink_needs_a_counterpart_of_its_strength(self):
        """Lost, added, or drawn darker: seen in both directions, however pale."""
        frame = (10, 10, 190, 12, self.BLACK), (10, 110, 190, 112, self.BLACK)
        plain = canvas(200, 122, *frame)
        for v in (241, 205, 150):
            pale = canvas(200, 122, *frame, (40, 60, 160, 61, (v, v, v)))
            moved = canvas(200, 122, *frame, (42, 62, 162, 63, (v, v, v)))
            black = canvas(200, 122, *frame, (40, 60, 160, 61, self.BLACK))
            self.assertEqual(compare(pale, moved).verdict, "matched")
            for one, two in ((pale, plain), (plain, pale), (pale, black), (black, pale)):
                self.assertNotEqual(compare(one, two).verdict, "matched", v)
        self.assertIn("missing", compare(pale, plain).hint)

    def test_overlay_colours(self):
        a = canvas(60, 40, (5, 5, 20, 20, self.BLACK), (30, 5, 40, 20, self.BLACK))
        b = canvas(60, 40, (5, 5, 20, 20, self.BLACK), (30, 22, 40, 35, self.BLACK))
        o = overlay(a, b)
        seen = {tuple(o.data[i:i + 3]) for i in range(0, len(o.data), 3)}
        self.assertIn((255, 255, 255), seen)
        self.assertTrue(any(r == g == b < 200 for r, g, b in seen), "common ink is grey")
        self.assertTrue(any(r > 200 and max(g, b) < 150 for r, g, b in seen), "missing ink is red")
        self.assertTrue(any(b > 200 and max(r, g) < 150 for r, g, b in seen), "extra ink is blue")

    def test_speed_on_a_large_different_pair(self):
        """The target is 1 s for 1000 x 800; the limit here allows for a busy machine."""
        a = canvas(1000, 800, *[(x, y, x + 60, y + 2, self.BLACK)
                                for x in range(20, 900, 90) for y in range(20, 780, 40)])
        b = canvas(1000, 800, *[(x, y, x + 60, y + 2, self.BLACK)
                                for x in range(20, 900, 90) for y in range(20, 780, 38)])
        start = time.perf_counter()
        self.assertEqual(compare(a, b).verdict, "different")
        self.assertLess(time.perf_counter() - start, 5)


if __name__ == "__main__":
    unittest.main()
