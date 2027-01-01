"""Differential test: the JavaScript ports in studio.html against the Python
originals. Everything goes through Node in one process.

Documented boundary: JSON.parse reads 3.0 as the integer 3. Python rejects a
float coordinate; JavaScript cannot see it. Those cases are marked "json-int"
in test_validate.CASES, and test_float_boundary pins the difference down."""
import copy
import json
import random
import shutil
import subprocess
import unittest
from pathlib import Path

from tikzscene import NotOurDialect, SceneError, from_tikz, to_tikz, validate, wrap_document
from tikzscene.model import BEGIN, END
from tests import gen
from tests.test_validate import CASES, FOREIGN, fixture

NODE = shutil.which("node")
RUNNER = Path(__file__).with_name("js_core_runner.js")


def js(jobs):
    r = subprocess.run([NODE, str(RUNNER)], input=json.dumps([{"op": o, "arg": a} for o, a in jobs]),
                       capture_output=True, text=True, encoding="utf-8", timeout=300)
    if r.returncode:
        raise AssertionError(r.stderr[-2000:])
    return json.loads(r.stdout)


def py(fn, arg):
    """The same outcome format as the runner's."""
    try:
        return {"ok": fn(arg)}
    except (SceneError, NotOurDialect) as exc:
        return {"error": type(exc).__name__}


def outcome(result):
    return {k: v for k, v in result.items() if k != "problems"}


def body(*lines):
    return "\n".join([BEGIN, *lines, END])


def tikz_node(opts="", x="0", y="0", label="x"):
    return body(rf"\node{opts} (a) at ({x},{y}) {{{label}}};")


def tikz_edge(tail, opts=""):
    return body(r"\node (a) at (0,0) {};", r"\node (b) at (3,0) {};", rf"\draw{opts} (a) {tail}")


ODD_SPACES = ["\n", "\r", "\v", "\f", "\x1c", "\x1d", "\x1e", "\x1f", "\x85", "\xa0", "\u2028", "\u2029",
              "\u3000", "\ufeff", "\u200b", "\u180e"]


@unittest.skipUnless(NODE, "node not found: JavaScript ports not tested")
class JsCore(unittest.TestCase):
    maxDiff = 2000

    def assertAgree(self, texts):
        for text, got in zip(texts, js([("from", t) for t in texts])):
            with self.subTest(text=text):
                self.assertEqual(outcome(got), py(from_tikz, text))

    def test_random_scenes(self):
        scenes = [f(random.Random(seed)) for seed in range(300) for f in (gen.scene, gen.near)]
        texts = [to_tikz(s) for s in scenes]
        out = js([("to", json.dumps(s)) for s in scenes])
        back = js([("from", t) for t in texts])
        self.assertGreater(sum("bend" in e for s in scenes for e in s["edges"]), 50)
        for scene, text, a, b in zip(scenes, texts, out, back):
            self.assertEqual(a, {"ok": text})
            self.assertEqual(b, {"ok": scene})

    def test_wrap_document(self):
        text = to_tikz(fixture())
        whole = wrap_document(text)
        self.assertEqual(js([("wrap", text)]), [{"ok": whole}])
        older, old = whole.replace("\\usepackage{amsmath,amssymb,bm,mathrsfs}\n", ""), whole.replace(",bm,mathrsfs", "")
        self.assertEqual(len({older, old, whole}), 3)
        for text in (whole, old, older):
            self.assertEqual(from_tikz(text), fixture())
        self.assertAgree([whole, old, older, whole.replace("amssymb", "xcolor")])

    def test_every_bad_case_is_rejected(self):
        cases = []
        for name, layer, mutate in CASES:
            s = fixture()
            mutate(s)
            cases.append((name, layer, s))
        for (name, layer, s), got in zip(cases, js([("check", json.dumps(s)) for _, _, s in cases])):
            with self.subTest(name):
                with self.assertRaises(SceneError) as cm:
                    validate(s)
                if layer == "json-int":
                    self.assertEqual(got, {"ok": True})
                    continue
                self.assertEqual(got.get("error"), "SceneError")
                where = [p.split(":")[0] for p in cm.exception.problems]
                self.assertEqual([p.split(":")[0] for p in got["problems"]], where)

    def test_float_boundary(self):
        s = fixture()
        s["nodes"][0]["x"] = 3.0
        t = copy.deepcopy(s)
        t["nodes"][0]["x"] = 3
        self.assertEqual(js([("to", json.dumps(s))]), [{"ok": to_tikz(t)}])
        s["nodes"][0]["x"] = 3.505
        self.assertEqual(js([("check", json.dumps(s))])[0]["error"], "SceneError")

    def test_foreign_tikz_is_refused(self):
        for src, got in zip(FOREIGN, js([("from", s) for s in FOREIGN])):
            with self.subTest(src=src):
                self.assertEqual(got.get("error"), "NotOurDialect")

    def test_malformed_scenes(self):
        """Wrong types everywhere, including keys that mean something to JavaScript."""
        rng, scenes = random.Random(7), [None, [], {}, 3, "x", {"version": 1}, {"version": 1, "nodes": {}, "edges": []}]
        values = [None, True, False, 0, -1, 1.5, 0.65, 0.4, 0.655, 1e300, 501, "-|", "above", "", "a", "a\n", "A", "#FFFFFF", "#FFFFFF\n", "thick", "->", "<->", "dotted", "bar", "hookleft", [[0, 0], [1, 1], [2, 0]], [[0, 0]], [[0, 0, 0], [1, 1]], [[0.5, 0], [1, 1], [2, 2]], [[0.505, 0], [1, 1], [2, 2]],
                  [], {}, "x" * 120, "x" * 121, r"\Huge " + "x" * 120, r"\parbox{30mm}{" + "x" * 380 + "}", "x" * 401, "\U0001d6fc" * 400, "\U0001d6fc" * 401, "a\u2028b", "\\", "{", "}{", "٣", "constructor"]
        keys = ["id", "shape", "x", "y", "minw", "minh", "pad", "draw", "fill", "textcolor", "width", "rounded", "aspect", "pos", "dash", "double", "starttip", "endtip", "label", "label2", "points", "closed", "tension", "handles", "opacity", "rotate", "scale", "out", "in", "loose", "gapstart", "gapend", "place",
                "from", "to", "arrow", "bend", "route", "loop", "color", "dashed", "__proto__", "constructor", "toString"]
        values += [180, -180, 180.5, 30, [None], [None, None], [[1, 2, 3, 4], None], [[1, 2, 3, 4]], [[1, 2, 3], None], [[1, 2, 3, 501], [0, 0, 0, 0.005]], 4, 8, 20, 60.5, 99, 100]
        for _ in range(3000):
            s = gen.near(rng)
            objs = s["nodes"] + s["edges"] + s.get("curves", [])
            if not objs:
                continue
            o = rng.choice(objs)
            if rng.random() < 0.15:
                o.pop(rng.choice(sorted(o)))
            else:
                o[rng.choice(keys)] = rng.choice(values)
            scenes.append(s)
        for s, got in zip(scenes, js([("check", json.dumps(s)) for s in scenes])):
            want = py(lambda x: validate(x) or True, s)
            self.assertEqual(outcome(got), want, s)

    def test_python_string_traps(self):
        t = [tikz_node(x=x) for x in
             ["-0", "0.125", "0.1250", "0.1255", "-0.005", "0.1", "0.10", "00.3", "0.25", "50", "50.1", "٣", "۱٫۲", "۱.۲", "\U0001d7d9", "٣.٥", "1.", ".5", "+1", "1e1",
              "0." + "9" * 40, "0.1" + "0" * 40, "0.1" + "0" * 26 + "4", "0.1" + "0" * 26 + "6", "0.1" + "0" * 40 + "1", "²", "½"]]
        t += [tikz_node(f"[minimum width={w}cm]") for w in
              ["3", " 3", "3 ", "\u30003", "_1", "1_0", "1e1", "1E+1", "1e-1", "1e-2", "+3", "-3", "0", "0e-5", ".5", "5.", ".", "", "nan", "inf",
               "Infinity", "٣", "1e30", "1 0", "3e", "\ufeff3", "0x1"]]
        t += [tikz_node(o) for o in ["[]", "[ ]", "[draw,]", "[ draw , thick ]", "[draw,\u2003thick]", "[draw,\ufeffthick]", "[circle, ellipse]",
                                     "[minimum size=3]", "[diamond, aspect=2]", "[diamond, aspect=1]", "[diamond, aspect=2.0]", "[diamond, aspect=.5]", "[diamond, aspect=0.4]", "[diamond, aspect=٢]", "[aspect=2]", "[draw=black, fill=white]", "[draw, line width=0.65pt]", "[draw, line width=0.4pt]", "[draw, line width=0.80pt]", "[draw, line width=1pt]", "[draw, line width=1]", "[draw, line width=.5pt]", "[draw, line width=0.655pt]", "[draw, dashed]", "[draw, dotted, dashed]", "[dashed]", "[inner sep=2.5pt]", "[inner sep=2.50pt]", "[inner sep=2.505pt]", "[inner sep=٣pt]", "[inner sep=003pt]", "[fill=constructor]", "[fill=c12345G]"]]
        t += [tikz_node(label=x) for x in ["", " ", "a{b}c", "a}b", "\\}", "\\", "\\\U0001d6fc}", "a;", "{}", "}; x", "a\\"]]
        t += [tikz_edge(x) for x in ["-- (b);", "-| (b);", "|- (b);", "|| (b);", "-| node[midway, auto] {l} (b);", "to[loop above] (a);", "to[loop above] (b);", "to[loop up] (a);", "to[loop above] node[midway, auto] {l} (a);", "--  (b);", "-- (b) ;", "-- (b);\u2028", "to[bend left=30] (b);", "to[bend left=0] (b);",
                                     "to[bend right=030] (b);", "to[bend right=٣٠] (b);", "to[bend left=91] (b);", "to[bend left=-3] (b);",
                                     "to[bend left=" + "9" * 400 + "] (b);", "-- node[midway, auto] {} (b);", "-- node[midway, auto] {l} (b);",
                                     "-- node[midway, auto] {l}(b);", "-- node[pos=0.3, auto] {l} (b);", "-- node[pos=0.30, auto] {l} (b);", "-- node[pos=0.5, auto] {l} (b);", "-- node[pos=0.05, auto] {l} (b);", "-- node[pos=0.04, auto] {l} (b);", "-- node[pos=0.٣, auto] {l} (b);", "-- node[pos=.3, auto] {l} (b);", "-- node[pos=0.305, auto] {l} (b);", "-- node[pos=0.3, auto] {} (b);", "-- node[midway] {l} (b);", "-- (a);", "-- (zz);", "-- (constructor);"]]
        t += [tikz_edge("-- (b);").replace("\\draw", "\\draw" + o) for o in
              ["[-]", "[{Bar}-{To}]", "[{Bar}-]", "[-{Hooks[left]}]", "[-{Stealth}]", "[{}-{}]", "[-{Foo}]", "[double, -{Implies}]", "[-{Implies}, double]",
               "[-{Implies}]", "[double, ->]", "[double]", "[{Implies}-{Implies}, double, dotted]", "[dotted]", "[dashed, dotted]", "[-{To[] To[]}, thick]",
               "[-{To]", "[->, -{Bar}]", "[-{Bar}, ->]", "[-{constructor}]", "[{Bar}]", "[- {Bar}]"]]
        t += [body(r"\coordinate (a) at (0,0);", b, d) for b in (r"\node (b) at (3,0) {};", r"\coordinate (b) at (3,0) ;", r"\coordinate (b) at (3,0);", r"\coordinate[draw] (b) at (3,0);")
              for d in (r"\draw (a) -- (b);", r"\draw[line cap=round] (a) -- (b);", r"\draw[dashed] (a) -- (b);", r"\draw[dashed, line cap=round] (a) -- (b);")]
        t += [body(x) for x in (r"\draw plot[smooth, tension=0.7] coordinates {(0,0) (1,1)};", r"\draw[->, thick] plot[smooth, tension=1] coordinates {(0,0) (1,1) (2,0)};",
                               r"\fill[fill=black] plot[smooth cycle, tension=0.7] coordinates {(0,0) (1,1) (2,0)};", r"\fill plot[smooth cycle, tension=0.7] coordinates {(0,0) (1,1) (2,0)};",
                               r"\draw plot[smooth cycle, tension=0.7] coordinates {(0,0) (1,1)};", r"\draw[-{Bar}] plot[smooth cycle, tension=0.7] coordinates {(0,0) (1,1) (2,0)};",
                               r"\draw plot[smooth, tension=2.1] coordinates {(0,0) (1,1)};", r"\draw plot[smooth, tension=0.75] coordinates {(0,0) (1,1)};", r"\draw plot[smooth, tension=0.7] coordinates {(0,0)  (1,1)};",
                               r"\draw[double] plot[smooth, tension=0.7] coordinates {(0,0) (1,1)};", r"\draw plot coordinates {(0,0) (1,1)};", r"\draw (0,0) -- (1,1);", r"\draw (0,0) -- (1,1) -- cycle;", r"\fill[fill=black] (0,0) -- (1,1) -- (2,0) -- cycle;", r"\draw[->] (0,0) -- (1,1) -- (2,0);", r"\draw (0,0);", r"\draw (0,0) -- cycle;", r"\draw (0,0)-- (1,1);", r"\draw (0,0) -- (1,1) --cycle;", r"\draw plot[smooth cycle, tension=0] coordinates {(0,0) (1,1) (2,0)};", r"\draw plot[smooth, tension=0.7] coordinates {(0,0) (1,1.55)};")]
        t += [body(r"\node (a) at (0,0) {};", r"\draw plot[smooth, tension=0.7] coordinates {(0,0) (1,1)};")]
        t += [tikz_edge(x) for x in ["-- node[midway, auto] {l} node[midway, auto, swap] {m} (b);", "-- node[midway, auto, swap] {m} (b);", "-- node[midway, auto] {l} node[pos=0.3, auto, swap] {m} (b);",
                                     "-- node[pos=0.3, auto] {l} node[pos=0.3, auto, swap] {m} (b);", "-- node[midway, auto] {l} node[midway, auto, swap] {} (b);", "-- node[midway, above] {l} (b);", "-- node[pos=0.3, left] {l} node[pos=0.3, right] {m} (b);", "-- node[pos=0.3, left] {l} node[pos=0.3, above] {m} (b);", "-- node[midway, left] {l} node[midway, auto, swap] {m} (b);", "-- node[midway, auto] {l} node[midway, below] {m} (b);", "-- node[midway, above left] {l} (b);", "to[loop above] node[midway, above] {l} (a);"]]
        t += [tikz_node(o) for o in ["[rotate=30]", "[rotate=-30]", "[rotate=-0]", "[rotate=0]", "[rotate=-180]", "[rotate=180]", "[rotate=--3]", "[rotate=]", "[rotate=030]", "[rotate=1.50]", "[scale=2]", "[scale=1]", "[scale=-1]", "[scale=0.5]", "[scale=.5]", "[scale=2, rotate=3]", "[rotate=3, scale=2]",
                                     "[draw, double]", "[double]", "[draw, double, dashed]", "[draw, rounded corners]", "[draw, rounded corners=4pt]", "[draw, rounded corners=3pt]", "[draw, rounded corners=3]", "[draw, rounded corners=3mm]", "[draw, rounded corners=]",
                                     "[fill=black, fill opacity=0.3, text opacity=1]", "[fill=black, fill opacity=0.3]", "[text opacity=1]", "[fill opacity=0.3, text opacity=1]", "[fill=black, fill opacity=0.30, text opacity=1]", "[fill=black, fill opacity=1, text opacity=1]", "[fill=black, fill opacity=.3, text opacity=1]", "[fill=black, text opacity=1, fill opacity=0.3]", "[fill=black, opacity=0.3]"]]
        t += [tikz_edge("to[" + x + "] (" + end + ");") for end in "ab" for x in
              ["out=30, in=150", "out=30,in=150", "in=150, out=30", "out=30", "in=30", "out=-180, in=0", "out=180, in=-0", "out=181, in=0", "out=030, in=0", "out=1.5, in=-1.5", "out=a, in=b", "loop, out=30, in=150", "out=30, in=150, loop", "out=30, in=150, loop, looseness=3", "out=30, in=150, looseness=3, loop", "loop, out=30", "loop", "", "out=30, in=150, looseness=2", "out=30, in=150, looseness=1", "out=30, in=150, looseness=1.0", "out=30, in=150, looseness=8", "loop, out=30, in=150, looseness=8", "loop, out=30, in=150, looseness=1", "loop above, looseness=5", "loop above, looseness=8", "looseness=5, loop above", "loop above, loop below", "loop constructor",
               "bend left", "bend left=30, looseness=2", "bend left=30, looseness=0", "bend left=30, looseness=21", "bend left=30, bend left=30", "bend left=30, out=3, in=4", "bend left=30,", "bend left=30, looseness=.5", "loop above=3"]]
        t += [tikz_edge(x, o) for o in ("[rounded corners]", "[rounded corners=3pt]", "[opacity=0.3]", "[opacity=0.30]", "[opacity=1]", "[fill opacity=0.3]", "[shorten <=2pt]", "[shorten >=1.5pt]", "[shorten >=2pt, shorten <=1pt]", "[shorten >=0pt]", "[shorten >=2]", "[shorten =2pt]", "[shorten >=70pt]") for x in ("-- (b);", "-| (b);", "-- node[midway, auto] {l} (b);")]
        t += [body("\\" + x + ";") for x in
              ["draw (0,0) .. controls (1,1) and (2,2) .. (3,0)", "draw (0,0) .. controls (1,1) .. (3,0)", "draw (0,0) -- (1,1) .. controls (1,1) and (2,2) .. (3,0) -- cycle", "draw (0,0) .. controls (1,1) and (2,2) .. cycle", "draw (0,0) -- (3,3) .. controls (1,1) and (2,2) .. cycle", "draw (0,0) -- (1,0) -- (3,3) .. controls (1,1) and (2,2) .. cycle",
               "draw (0,0) -- cycle -- (1,1) -- (2,2)", "fill[fill=black] (0,0) .. controls (1,1) and (2,2) .. (3,0) -- cycle", "draw (0,0) ..controls (1,1) and (2,2).. (3,0)", "draw (0,0) .. controls (1,1) and (2,2.001) .. (3,0)", "draw (0,0) .. controls (1,1) and (2,55) .. (3,0)", "draw[->] (0,0) .. controls (1,1) and (2,2) .. (3,0) -- (4,0)",
               "draw[rounded corners] (0,0) -- (1,1)", "draw[rounded corners] (0,0) .. controls (1,1) and (2,2) .. (3,0)", "draw[rounded corners=2pt] plot[smooth, tension=0.7] coordinates {(0,0) (1,1)}", "draw[opacity=0.3] (0,0) -- (1,1)", "draw[fill opacity=0.3] (0,0) -- (1,1)", "draw[fill=black, opacity=0.3] (0,0) -- (1,1)", "draw[fill=black, fill opacity=0.3] (0,0) -- (1,1)", "draw[fill opacity=0.3, fill=black] (0,0) -- (1,1)", "fill[fill=black, fill opacity=0.05] (0,0) -- (1,1) -- (2,0) -- cycle"]]
        for c in ODD_SPACES:
            good = to_tikz(fixture())
            t += [good + c, c + good, good.replace("\n", c + "\n"), good.replace("\n", c), good.replace("Start", "St" + c + "art"),
                  tikz_node(f"[draw,{c}thick]"), tikz_node(label=f"a{c}b")]
        t += ["", "\n", BEGIN, BEGIN + "\n" + END, "% c\n" + BEGIN + "\n%\n" + END, body(r"\definecolor{c123456}{HTML}{123457}"),
              body(r"\node (a) at (0,0) {};", r"\definecolor{c123456}{HTML}{123456}"), tikz_edge("-- (b);") .replace(END, "\\node (c) at (1,1) {};\n" + END),
              body(r"\node (abcdefghijklmnopq) at (0,0) {};"), body(r"\node (a) at (0,0) {};", r"\node (a) at (1,0) {};")]
        self.assertAgree(t)

    def test_mutated_code(self):
        """Small random edits of valid code: both sides must take or refuse alike."""
        rng, texts = random.Random(11), []
        bits = list("{}[]()\\%#&,;=.-0123456789 abcmdx\n\t") + ODD_SPACES + ["٣", "\U0001d6fc", "--", "cm", "circle", "draw", "bend left=", "node", "white", "e1"]
        for seed in range(3000):
            s = to_tikz(gen.near(random.Random(seed)))
            for _ in range(rng.randint(1, 3)):
                i = rng.randrange(len(s) + 1)
                j = min(len(s), i + rng.choice([0, 0, 1, 1, 2, 8]))
                s = s[:i] + rng.choice(["", rng.choice(bits)]) + s[j:]
            texts.append(s)
        want = [py(from_tikz, t) for t in texts]
        self.assertGreater(sum("ok" in w for w in want), 100)
        self.assertGreater(sum("error" in w for w in want), 100)
        for text, w, got in zip(texts, want, js([("from", t) for t in texts])):
            self.assertEqual(outcome(got), w, text)


if __name__ == "__main__":
    unittest.main()
