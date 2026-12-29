"""The oracle: TeX, not our code, decides what "valid TikZ" means.

Uses `pdflatex` from PATH. For MiKTeX from WSL, see README (TIKZ_PDFLATEX,
TIKZ_WORKDIR). Skipped when no pdflatex is found.
"""
import itertools
import json
import os
import random
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from tikzscene import to_document, to_tikz, validate, wrap_document
from tikzscene.model import CURVE_LIMIT_PT, SHAPES, curve_gap_pt
from tests import gen

FIX = Path(__file__).parent / "fixtures"
PDFLATEX = os.environ.get("TIKZ_PDFLATEX") or shutil.which("pdflatex")
WORKDIR = os.environ.get("TIKZ_WORKDIR") or None


def compile_ok(document):
    with tempfile.TemporaryDirectory(dir=WORKDIR) as d:
        Path(d, "fig.tex").write_text(document, encoding="utf-8")
        r = subprocess.run(
            [PDFLATEX, "-interaction=nonstopmode", "-halt-on-error", "fig.tex"],
            cwd=d, capture_output=True, text=True, errors="replace", timeout=300)
        return r.returncode == 0, r.stdout[-1500:]


def reach_scene(sa, sb, k, diagonal, bend):
    """Two nodes carrying 'W'*k labels, placed as far apart as the reach
    check allows: the boundary where a sound check matters most."""
    a = {"id": "a", "shape": sa, "x": 0, "y": 0, "draw": "#000000", "label": "W" * k}
    b = {"id": "b", "shape": sb, "x": 0, "y": 0, "draw": "#000000", "label": "W" * k}
    for n in (a, b):
        if n["shape"] == "point":
            del n["draw"], n["label"]
    d = 0
    while True:
        b["x"] = d + 1
        b["y"] = d + 1 if diagonal else 0
        if max(curve_gap_pt(a, b)) > CURVE_LIMIT_PT:
            break
        d += 1
    b["x"], b["y"] = d, (d if diagonal else 0)
    return {"version": 1, "nodes": [a, b],
            "edges": [{"from": "a", "to": "b", "arrow": "->", "bend": bend,
                       "label": "x"}]}


@unittest.skipUnless(PDFLATEX, "no pdflatex found: set TIKZ_PDFLATEX (see README)")
class Compiles(unittest.TestCase):

    def assertBatchCompiles(self, scenes):
        """One pdflatex run for the batch; on failure, find the culprit."""
        ok, _ = compile_ok(wrap_document("".join(to_tikz(s) for s in scenes)))
        if ok:
            return
        for s in scenes:
            ok, log = compile_ok(to_document(s))
            self.assertTrue(ok, f"\n{json.dumps(s)}\n{log}")
        self.fail("the batch failed although every scene compiles alone")

    def test_fixture(self):
        scene = json.loads((FIX / "flowchart.json").read_text(encoding="utf-8"))
        ok, log = compile_ok(to_document(scene))
        self.assertTrue(ok, log)

    def test_random_scenes(self):
        n = int(os.environ.get("TIKZ_COMPILE_N", "40"))
        self.assertBatchCompiles(
            [gen.scene(random.Random(1000 + k)) for k in range(n)]
            + [gen.near(random.Random(2000 + k)) for k in range(n)])

    def test_curves_at_the_edge_of_the_reach_check(self):
        """Soundness: whatever the check accepts, TeX must accept."""
        scenes = []
        for sa, sb in itertools.product(SHAPES, SHAPES):
            for k, diagonal, bend in itertools.product((1, 12), (False, True), (90, -90, 1)):
                s = reach_scene(sa, sb, k, diagonal, bend)
                validate(s)
                scenes.append(s)
        self.assertBatchCompiles(scenes)

    def test_the_tikz_limit_still_exists(self):
        """Characterisation test of the dependency, not of our code. If this
        starts passing, a TikZ update removed the overflow and the reach
        check can be relaxed."""
        doc = wrap_document(
            "\\begin{tikzpicture}\n"
            "  \\node (a) at (0,0) {A};\n  \\node (b) at (40,0) {B};\n"
            "  \\draw (a) to[bend left=30] (b);\n\\end{tikzpicture}\n")
        ok, _ = compile_ok(doc)
        self.assertFalse(ok, "TikZ now handles 40 cm curves: relax CURVE_LIMIT_PT")


if __name__ == "__main__":
    unittest.main()
