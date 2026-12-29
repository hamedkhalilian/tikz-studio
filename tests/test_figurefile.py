import json
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

from tikzscene import from_tikz, to_tikz
from tikzscene.figurefile import FigureFile, FileError
from tikzscene.render import render_document
from tikzscene.server import make_server
from tests.test_server import ServerCase, Scripted

SCENE = {"version": 1, "nodes": [{"id": "a", "shape": "rectangle", "x": 0, "y": 0, "draw": "#1F3A5F", "label": "A"},
                                 {"id": "b", "shape": "circle", "x": 40, "y": 0, "draw": "#000000", "label": "B"}],
         "edges": [{"from": "a", "to": "b", "arrow": "->"}]}
MOVED = json.loads(json.dumps(SCENE))
MOVED["nodes"][1]["y"] = 20
FOREIGN = ("\\documentclass[tikz]{standalone}\n% \\begin{tikzpicture} in a comment, 5\\% sure\n\\begin{document}\n"
           "\\begin{tikzpicture}[scale=2]\n  \\draw (0,0) -- (1,1);\n\\end{tikzpicture}\n\\end{document}\n")


class Base(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = Path(d.name)
        self.path = self.dir / "fig ä.tex"

    def put(self, text, encoding="utf-8"):
        self.path.write_bytes(text.encode(encoding))
        return FigureFile(self.path)

    def text(self):
        return self.path.read_bytes().decode("utf-8")


class File(Base):
    def test_new_file(self):
        f = FigureFile(self.path)
        r = f.read()
        self.assertEqual(r["scene"]["nodes"], [])
        f.write(SCENE, r["base"])
        self.assertEqual(self.text(), to_tikz(SCENE))
        self.assertEqual(f.read()["scene"], SCENE)

    def test_only_the_picture_changes(self):
        before, after = "\\begin{figure}\n\\resizebox{5cm}{!}{", "}\n\\caption{Flow, 5\\% off}\n\\end{figure}\n"
        for eol in ("\n", "\r\n"):
            f = self.put((before + to_tikz(SCENE).rstrip("\n") + after).replace("\n", eol))
            r = f.read()
            self.assertEqual(r["scene"], SCENE)
            for s in (MOVED, SCENE, MOVED):              # repeated saves add nothing
                r = f.write(s, r["base"])
                self.assertIsNone(r["backup"])
                self.assertEqual(self.text(), (before + to_tikz(s).rstrip("\n") + after).replace("\n", eol))

    def test_foreign_picture_in_a_document(self):
        f = self.put(FOREIGN)
        r = f.read()
        self.assertIsNone(r["scene"])
        w = f.write(SCENE, r["base"])
        self.assertEqual((self.dir / w["backup"]).read_text("utf-8"), FOREIGN)
        self.assertIn("\\usetikzlibrary{arrows.meta,shapes.geometric}\n\\begin{document}", self.text())
        self.assertIn("5\\% sure", self.text())
        self.assertEqual(f.read()["scene"], SCENE)
        render_document(self.text())                     # the document still compiles
        self.assertIsNone(f.write(MOVED, w["base"])["backup"])
        self.assertEqual(self.text().count("usetikzlibrary"), 2)      # header comment + the one line

    def test_change_by_another_program(self):
        f = self.put(to_tikz(SCENE))
        base = f.read()["base"]
        other = "% theirs\n" + to_tikz(MOVED)
        self.put(other)
        with self.assertRaises(FileError) as c:
            f.write(SCENE, base)
        self.assertEqual(c.exception.kind, "changed")
        self.assertEqual(self.text(), other)
        w = f.write(SCENE, base, overwrite=True)
        self.assertEqual((self.dir / w["backup"]).read_text("utf-8"), other)

    def test_backups_are_never_replaced(self):
        for k in range(3):
            f = self.put(FOREIGN.replace("(1,1)", f"({k},1)"))
            f.write(SCENE, f.read()["base"])
        self.assertEqual(len(list(self.dir.glob("*.bak*"))), 3)

    def test_unsuitable_files(self):
        pic = to_tikz(SCENE)
        for text in ("plain text", pic + pic, "\\begin{tikzpicture}", "x" * 300000):
            with self.subTest(text[:20]), self.assertRaises(FileError):
                self.put(text)

    def test_latin1(self):
        f = self.put("% Übersicht\n" + to_tikz(SCENE), "latin-1")
        base = f.read()["base"]
        w = f.write(MOVED, base)
        self.assertIn("% Übersicht".encode("latin-1"), self.path.read_bytes())
        bad = json.loads(json.dumps(SCENE))
        bad["nodes"][0]["label"] = "Šum"
        kept = self.path.read_bytes()
        with self.assertRaises(FileError):
            f.write(bad, w["base"])
        self.assertEqual(self.path.read_bytes(), kept)


class Api(ServerCase):
    def test_without_a_file(self):
        self.assertIsNone(self.call("GET", "/api/health")[1]["file"])
        self.assertEqual(self.call("GET", "/api/file")[0], 404)
        self.assertEqual(self.call("POST", "/api/file", {"scene": SCENE, "base": "x"})[0], 404)

    def test_round_trip_and_conflict(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "f.tex"
            path.write_text(to_tikz(SCENE), "utf-8")
            self.server.figure = FigureFile(path)
            r = self.call("GET", "/api/file")[1]
            self.assertEqual(r["scene"], SCENE)
            s, w = self.call("POST", "/api/file", {"scene": MOVED, "base": r["base"]})
            self.assertEqual(s, 200)
            self.assertEqual(from_tikz(path.read_text("utf-8")), MOVED)
            self.assertEqual(self.call("POST", "/api/file", {"scene": SCENE, "base": r["base"]})[0], 409)
            self.assertEqual(self.call("POST", "/api/file", {"scene": {"version": 1}, "base": w["base"]})[0], 400)
            self.assertEqual(self.call("POST", "/api/file", {"scene": SCENE, "base": w["base"], "path": "/etc/x"})[0], 200)
            self.assertEqual(self.call("GET", "/api/file", headers={"Origin": "https://evil.example"})[0], 403)


class Process(Base):
    def test_stops_with_its_parent_and_keeps_its_port(self):
        urls = []
        for _ in range(2):
            p = subprocess.Popen([sys.executable, "-m", "tikzscene.server", "--file", str(self.path), "--exit-with-stdin"],
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                 cwd=Path(__file__).resolve().parent.parent)
            urls.append(p.stdout.readline().split()[2])
            p.stdin.close()
            self.assertEqual(p.wait(10), 0)
            p.stdout.close()
        self.assertEqual(urls[0], urls[1])


if __name__ == "__main__":
    unittest.main()
