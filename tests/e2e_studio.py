"""End-to-end check of tikzscene/studio.html in a real browser.

    python tests/e2e_studio.py [--shots DIR] [--no-geometry]

Needs `playwright` and a Chrome/Chromium (env CHROME, default
/usr/bin/google-chrome). The HTTP API is a small stub in this file, so neither
TeX nor a model is needed -- except for the last part, which typesets five
scenes with pdflatex and compares them with what the canvas draws (skipped
without pdflatex or pdfminer.six). Not a unittest: it is slow and needs a browser.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import xml.etree.ElementTree as ET
import zlib
from http.server import BaseHTTPRequestHandler, SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tikzscene import from_tikz, to_tikz, validate, wrap_document  # noqa: E402

HTML = ROOT / "tikzscene" / "studio.html"
FIXTURE = json.loads((ROOT / "tests/fixtures/flowchart.json").read_text(encoding="utf-8"))
CHROME = os.environ.get("CHROME", "/usr/bin/google-chrome")
FOREIGN = "\\begin{tikzpicture}\n  \\draw (0,0) rectangle (2,1);\n\\end{tikzpicture}\n"
IMPORTED = {"version": 1, "nodes": [{"id": "box", "shape": "rectangle", "x": 10, "y": 5, "minw": 20, "minh": 10, "draw": "#000000"}], "edges": []}


# ---------------------------------------------------------------- API stub
def png(w, h, rgb):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
    raw = (b"\0" + bytes(rgb) * w) * h
    return base64.b64encode(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")).decode()


class Stub(BaseHTTPRequestHandler):
    status, polls, requests, tex_error = "approximate", 0, [], False
    result_scene = IMPORTED

    hold, cancelled = False, 0

    def log_message(self, *a):
        pass

    def send(self, code, body, kind="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        Stub.requests.append(self.path)
        if self.path == "/":
            self.send(200, HTML.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/health":
            self.send(200, {"tex": True, "raster": True, "llm": {"ok": True, "model": "stub:7b", "message": "ready"}})
        elif self.path == "/api/import/j1":
            Stub.polls += 1
            if Stub.polls < 3 or Stub.hold:
                self.send(200, {"state": "running", "progress": "asking the model"})
            else:
                scene = None if Stub.status == "render-only" else Stub.result_scene
                self.send(200, {"state": "done", "progress": "", "result": {
                    "status": Stub.status, "scene": scene, "message": "Extra ink on the right.", "score": 0.12, "attempts": [],
                    "original_png": png(80, 40, (220, 230, 240)), "candidate_png": png(80, 40, (240, 230, 220)),
                    "overlay_png": png(80, 40, (240, 180, 180))}})
        else:
            self.send(404, {"error": {"kind": "not_found", "message": "no such page"}})

    def do_POST(self):
        Stub.requests.append(self.path)
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/api/import":
            Stub.polls = 0
            self.send(200, {"job": "j1"})
        elif self.path == "/api/import/j1/cancel":
            Stub.cancelled += 1
            self.send(200, {})
        elif Stub.tex_error:
            self.send(422, {"error": {"kind": "tex", "message": "pdflatex stopped.", "log":
                      "This is pdfTeX\nnoise\n! Undefined control sequence.\nl.9 \\foo\n         {x}\nmore noise"}})
        else:
            if "scene" in body:
                validate(body["scene"])
            self.send(200, {"png": png(300, 200, (250, 250, 250)), "width": 300, "height": 200, "tikz": ""})


class Static(SimpleHTTPRequestHandler):
    """The repository on a plain static host, as on GitHub Pages: no API, 404 is an HTML page."""
    requests = []

    def __init__(self, *a):
        super().__init__(*a, directory=str(ROOT))

    def log_message(self, *a):
        pass

    def do_GET(self):
        Static.requests.append(self.path)
        super().do_GET()


# ----------------------------------------------------------------- helpers
class Studio:
    def __init__(self, page):
        self.page = page

    def js(self, expr):
        return self.page.evaluate(expr)

    def scene(self):
        s = self.js("scene")
        validate(s)                                  # the page must never hold an invalid scene
        return s

    def node(self, nid):
        return next(n for n in self.scene()["nodes"] if n["id"] == nid)

    def code(self):
        return self.page.locator("#code").input_value()

    def at(self, x, y):
        """Screen position of a point in mm."""
        r = self.page.locator("#canvas").bounding_box()
        v = self.js("view")
        return r["x"] + v["x"] + x * 4 * v["z"], r["y"] + v["y"] - y * 4 * v["z"]

    def click(self, x, y, **kw):
        self.page.mouse.click(*self.at(x, y), **kw)

    def drag(self, a, b, alt=False, steps=6):
        m = self.page.mouse
        m.move(*self.at(*a))
        m.down()
        if alt:
            self.page.keyboard.down("Alt")
        m.move(*self.at(*b), steps=steps)
        m.up()
        if alt:
            self.page.keyboard.up("Alt")

    def handle(self, name):
        b = self.page.locator(f"[data-handle={name}]").bounding_box()
        r, v = self.page.locator("#canvas").bounding_box(), self.js("view")
        cx, cy = b["x"] + b["width"] / 2, b["y"] + b["height"] / 2
        return (cx - r["x"] - v["x"]) / 4 / v["z"], -(cy - r["y"] - v["y"]) / 4 / v["z"]

    def line(self, k=0):
        return self.page.locator(".edge .line").nth(k).get_attribute("d")

    def undo_depth(self):
        return self.js("undoStack.length")

    def load(self, s):
        self.js(f"replaceScene({json.dumps(s)})")

    def type_code(self, text):
        self.page.locator("#code").fill(text)
        self.page.wait_for_timeout(400)


def eq(got, want, what):
    if got != want:
        raise AssertionError(f"{what}\n  got:  {got!r}\n  want: {want!r}")


def ok(cond, what):
    if not cond:
        raise AssertionError(what)


# ------------------------------------------------------------------ checks
def check_draw_and_edit(s):
    p = s.page
    p.keyboard.press("r")
    s.drag((-50, 30), (-20, 20))                      # rectangle by dragging
    ok(p.locator("#inline").is_visible(), "ready to write in it")
    p.keyboard.type("ce")
    p.keyboard.press("Backspace")                     # letters are text now, not shortcuts, and nothing is deleted
    eq((len(s.scene()["nodes"]), s.js("tool"), p.locator("#inline input").input_value()), (1, "select", "c"), "typing goes into the shape")
    p.keyboard.press("Escape")
    p.keyboard.press("c")
    s.click(30, 0)                                    # circle by clicking
    p.keyboard.press("Enter")
    eq(s.scene()["nodes"], [
        {"id": "n1", "shape": "rectangle", "x": -35, "y": 25, "draw": "#1F3A5F", "minw": 30, "minh": 10},
        {"id": "n2", "shape": "circle", "x": 30, "y": 0, "draw": "#1F3A5F", "minw": 15, "minh": 15}], "two nodes")
    p.keyboard.press("g")
    s.drag((-35, 25), (30, 0))
    eq(s.scene()["edges"], [{"from": "n1", "to": "n2", "arrow": "->"}], "edge by dragging")
    eq(s.undo_depth(), 3, "one undo step per gesture")

    before, depth = s.line(), s.undo_depth()
    s.drag((-35, 25), (-34, 41))                      # drag a node: 5 mm snap
    eq((s.node("n1")["x"], s.node("n1")["y"]), (-35, 40), "snapped move")
    ok(s.line() != before, "the edge follows the node")
    ok("(n1) at (-3.5,4)" in s.code(), "the code follows the node")
    eq(s.undo_depth(), depth + 1, "a drag is one undo step")
    s.drag((-35, 40), (-31.9, 41.9), alt=True)        # Alt: 1 mm
    eq((s.node("n1")["x"], s.node("n1")["y"]), (-32, 42), "Alt bypasses the grid")
    p.keyboard.press("ArrowRight")
    p.keyboard.press("Shift+ArrowDown")
    eq((s.node("n1")["x"], s.node("n1")["y"]), (-27, 41), "nudging")

    depth = s.undo_depth()                            # resize by a corner handle
    x, y = s.handle("e")
    s.drag((x, y), (x + 5, y))
    eq(s.node("n1")["minw"], 40, "resize")
    s.drag(s.handle("e"), (-27, 41))
    ok("minw" not in s.node("n1"), "a width below the label's needs is no minimum")
    eq(s.undo_depth(), depth + 2, "resizes are single steps")
    p.keyboard.press("Control+z")
    p.keyboard.press("Control+z")
    eq(s.node("n1")["minw"], 30, "undo resize")


def check_edges(s):
    s.load({"version": 1, "nodes": [{"id": i, "shape": "rectangle", "x": x, "y": y, "draw": "#000000", "label": i}
                                    for i, x, y in (("a", 0, 0), ("b", 60, 0), ("c", 60, 40))],
            "edges": [{"from": "a", "to": "b", "arrow": "->"}]})
    s.click(30, 0)
    ok(s.page.locator("[data-handle=bend]").count() == 1, "the edge is selected")
    s.drag(s.handle("bend"), (30, 10))
    bend = s.scene()["edges"][0]["bend"]
    ok(30 <= bend <= 50 and bend % 5 == 0, f"bend left after dragging up: {bend}")
    ok(f"to[bend left={bend}]" in s.code(), "bend in the code")
    x, y = s.handle("bend")
    ok(abs(y - 10) < 1.5 and abs(x - 30) < 0.1, f"the curve passes near the pointer: {x, y}")
    s.drag(s.handle("bend"), (30, -8))
    ok(s.scene()["edges"][0]["bend"] < 0, "bend right after dragging down")
    s.drag(s.handle("bend"), (30, 0.3))
    ok("bend" not in s.scene()["edges"][0], "straight near zero")
    s.drag(s.handle("to"), (60, 40))
    eq(s.scene()["edges"], [{"from": "a", "to": "c", "arrow": "->"}], "reconnect the end")
    s.drag(s.handle("from"), (30, -25))
    eq((s.scene()["edges"][0]["from"], s.node("p1")["shape"]), ("p1", "point"), "dropped on nothing: a free end")
    s.drag(s.handle("from"), (60, 0))
    eq(s.scene()["edges"][0]["from"], "b", "reconnect the start")


def check_code(s):
    p = s.page
    s.load(FIXTURE)
    eq(s.code(), to_tikz(FIXTURE), "same text as Python")
    depth = s.undo_depth()
    s.type_code(s.code().replace("(done) at (0,0) {Done}", "(done) at (1.5,-1) {Finished}"))
    eq((s.node("done")["x"], s.node("done")["label"]), (15, "Finished"), "code edits reach the canvas")
    ok("Finished" in p.locator("[data-node=done]").text_content(), "and are drawn")
    eq(s.undo_depth(), depth + 1, "one undo step")
    s.type_code(s.code().replace("{Finished}", "{50% off}"))
    ok("unescaped '%'" in p.locator("#codemsg").inner_text(), "says why")
    ok("Line 10" in p.locator("#codemsg").inner_text(), "and where")
    eq(s.node("done")["label"], "Finished", "the canvas stays")
    mine = s.code()
    s.drag((45, 20), (45, 30))                        # working on the canvas must not eat the draft
    eq((s.node("reject")["y"], s.code()), (30, mine), "an unreadable draft survives canvas work")
    p.locator("#discard").click()
    eq(from_tikz(s.code()), s.scene(), "discarding shows the canvas code")

    s.click(0, 40)                                    # canvas -> line
    ok("(calc)" in p.locator(".ln.hl").inner_text(), "selected node highlights its line")
    pos = s.code().index("(valid) --")                # line -> canvas
    p.locator("#code").evaluate(f"e => {{ e.focus(); e.setSelectionRange({pos}, {pos}); }}")
    p.keyboard.press("ArrowRight")
    eq(s.js("[...selEdges]"), [2], "caret selects the edge on the canvas")
    eq(p.locator("#code").evaluate("e => e === document.activeElement"), True, "focus stays in the code")


def check_pending_input(s):
    """An entry still in a field when a drag starts must not get lost."""
    s.load(FIXTURE)
    s.click(0, 40)
    s.page.get_by_label("Min width").fill("3.4")
    s.drag((0, 0), (0, -10))
    eq((s.node("calc")["minw"], s.node("done")["y"]), (34, -10), "typed value and drag both applied")
    s.page.mouse.dblclick(*s.at(0, 40))
    s.page.keyboard.type("Edited")
    s.page.locator("#zin").click()
    eq(s.node("calc")["label"], "Edited", "leaving the inline editor keeps the text")


def check_undo(s):
    s.load(FIXTURE)
    s.page.locator("#canvas").focus()
    s.page.keyboard.press("Control+a")
    s.page.keyboard.press("Delete")
    eq(s.scene()["nodes"], [], "delete all")
    s.page.keyboard.press("Control+z")
    eq(s.scene(), FIXTURE, "undo restores exactly")
    s.page.keyboard.press("Control+Shift+z")
    eq(s.scene()["nodes"], [], "redo")
    s.page.keyboard.press("Control+z")


def check_multi(s):
    p = s.page
    s.load({"version": 1, "edges": [], "nodes": [
        {"id": "a", "shape": "rectangle", "x": 0, "y": 0, "minw": 20, "minh": 10, "draw": "#000000"},
        {"id": "b", "shape": "rectangle", "x": 37, "y": 12, "minw": 30, "minh": 10, "draw": "#000000"},
        {"id": "c", "shape": "circle", "x": 80, "y": -9, "minw": 14, "minh": 14, "draw": "#000000"}]})
    s.drag((-20, 25), (100, -25))                     # marquee
    eq(sorted(s.js("[...selNodes]")), ["a", "b", "c"], "marquee selects")
    p.get_by_role("button", name="Align middles").click()
    ys = {n["y"] for n in s.scene()["nodes"]}
    eq(len(ys), 1, "aligned")
    p.get_by_role("button", name="Distribute horizontally").click()
    n = s.scene()["nodes"]
    gaps = (n[1]["x"] - 15 - 10, 80 - 7 - n[1]["x"] - 15)
    ok(abs(gaps[0] - gaps[1]) <= 1, f"equal gaps up to rounding: {gaps}")
    p.get_by_role("button", name="Align left").click()
    eq([n["x"] for n in s.scene()["nodes"]], [0, 5, -3], "left edges at -10")
    p.locator("#canvas").focus()
    s.js("select(['a','b'])")
    x0 = s.node("a")["x"]
    p.keyboard.press("Control+c")
    p.keyboard.press("Control+v")
    eq(len(s.scene()["nodes"]), 5, "paste")
    p.keyboard.press("Control+d")
    eq(len(s.scene()["nodes"]), 7, "duplicate")
    s.js("select(['a','c'])")
    p.keyboard.press("ArrowUp")
    eq(s.node("a")["x"], x0, "nudged up only")

    s.js("select(['b'])")                             # rename: edges follow
    s.js("connect('a', 'b')")
    s.js("select(['b'])")
    name = p.get_by_label("Name")
    name.fill("9x")
    name.press("Enter")
    ok("starting with a letter" in p.locator("#inspector").inner_text(), "bad name explained")
    name.fill("target")
    name.press("Enter")
    eq(s.scene()["edges"][-1]["to"], "target", "edges follow a renamed node")
    x = p.get_by_label("x", exact=True)
    x.fill("2,3")
    x.press("Enter")
    eq(s.node("target")["x"], 23, "decimal comma")
    x.fill("2.3456")
    x.press("Enter")
    ok("three decimals" in p.locator("#inspector").inner_text(), "finer than 0.01 mm explained")
    eq(s.node("target")["x"], 23, "and not applied")
    x.fill("2.346")
    x.press("Enter")
    eq(s.node("target")["x"], 23.46, "but 2.346 cm is a place")
    x.press("ArrowUp")
    eq(s.node("target")["x"], 24.46, "one step is one mm")
    ok("at (2.446," in s.code(), "in the code, too")
    x.fill("2.3")
    x.press("Enter")


def check_widths_ways_loops(s):
    """Numbers for widths, dashed borders, right angles, loops."""
    p = s.page
    box = lambda i, x, y: {"id": i, "shape": "rectangle", "x": x, "y": y, "draw": "#000000", "minw": 20, "minh": 10}
    s.load({"version": 1, "nodes": [box("a", -40, 20), box("b", 30, -20)], "edges": [{"from": "a", "to": "b", "arrow": "->", "bend": 20, "label": "x", "pos": 30}]})
    edge = lambda: s.scene()["edges"][0]
    s.click(-40, 20)
    width = p.get_by_label("Line width in pt")
    width.fill("0,65")
    width.press("Enter")
    eq(s.node("a")["width"], 0.65, "a width as a number, decimal comma")
    ok("line width=0.65pt" in s.code(), "in the code")
    eq(p.locator("#inspector").get_by_label("Line", exact=True).input_value(), "own", "the list says: other")
    width.fill("0.8")
    width.press("Enter")
    eq(s.node("a")["width"], "thick", "a number with a name gets the name")
    width.fill("0.655")
    width.press("Enter")
    ok("two decimals" in p.locator("#inspector").inner_text(), "too fine: explained")
    width.fill("0.4")
    width.press("Enter")
    ok("width" not in s.node("a"), "the default is not stored")
    p.get_by_label("Style").select_option("dashed")
    ok(s.node("a")["dashed"] and p.locator("[data-node=a] .shape").get_attribute("stroke-dasharray"), "a dashed border")
    p.get_by_label("Border on").uncheck()
    ok(not {"dashed", "draw"} & set(s.node("a")), "no border, no dashes")
    p.keyboard.press("Escape")

    s.js("select([], [0])")
    p.get_by_role("button", name="Right angle: across first").click()
    eq((edge().get("route"), "bend" in edge()), ("-|", False), "a right angle instead of a bend")
    ok(p.get_by_label("Curvature in degrees, positive bends left").is_disabled(), "which cannot be bent")
    eq(p.locator(".bend[data-handle]").count(), 0, "so it has no dot for that")
    ok("(a) -| node[pos=0.3, auto] {x} (b)" in s.code(), "in the code")
    p.get_by_role("button", name="Reverse").click()
    eq(edge(), {"from": "b", "to": "a", "arrow": "->", "route": "|-", "label": "x", "pos": 70}, "backwards it is the other angle, on the same way")
    p.get_by_role("button", name="Straight or bent").click()
    ok("route" not in edge(), "straight again")

    p.keyboard.press("Escape")
    dot = {"id": "c", "shape": "circle", "x": 0, "y": 0, "minw": 2, "minh": 2, "pad": 0, "fill": "#000000"}
    s.load({"version": 1, "nodes": [dot, {"id": "t", "shape": "rectangle", "x": 0, "y": 2.4, "label": "$C$"}], "edges": []})
    s.click(0, 0)
    eq(s.js("[...selNodes]"), ["c"], "the rim of a text does not cover the dot beside it")
    s.click(0, 2.8)
    eq(s.js("[...selNodes]"), ["t"], "its letters can be grabbed")
    p.keyboard.press("Escape")
    s.load({"version": 1, "nodes": [box("a", -40, 20), box("b", 30, -20)], "edges": []})
    s.click(60, 60)
    p.keyboard.press("g")
    at = [s.at(*q) for q in ((-40, 20), (-15, 21), (-5, 20), (-39, 20))]
    p.mouse.move(*at[0])
    p.mouse.down()
    for q in at[1:]:
        p.mouse.move(*q, steps=4)
    p.mouse.up()
    eq(s.scene()["edges"], [{"from": "a", "to": "a", "loop": "right", "arrow": "->"}], "out and back: a loop on that side")
    ok("to[loop right] (a)" in s.code(), "in the code")
    p.get_by_role("button", name="Loop below").click()
    eq(edge()["loop"], "below", "the panel moves it")
    dot = p.locator(".bend[data-handle]").bounding_box()
    p.mouse.move(dot["x"] + dot["width"] / 2, dot["y"] + dot["height"] / 2)
    p.mouse.down()
    p.mouse.move(*s.at(-40, 50), steps=5)
    p.mouse.up()
    eq(edge()["loop"], "above", "and so does its dot")
    p.get_by_label("To", exact=True).select_option("b")
    eq(edge(), {"from": "a", "to": "b", "arrow": "->"}, "with another end it is a line")
    p.get_by_label("To", exact=True).select_option("a")
    eq(edge()["loop"], "above", "and back")
    eq(from_tikz(s.code()), s.scene(), "code and canvas agree")


def check_untrusted(s):
    evil = "<img src=x onerror=alert(1)>"
    s.load({"version": 1, "nodes": [{"id": "a", "shape": "rectangle", "x": 0, "y": 0, "draw": "#000000", "label": "a"},
                                    {"id": "b", "shape": "rectangle", "x": 0, "y": 30, "label": "b"}],
            "edges": [{"from": "a", "to": "b", "label": evil}]})
    s.click(0, 0)
    s.page.get_by_role("textbox", name="Label", exact=True).fill(evil)
    eq(s.node("a")["label"], evil, "label taken as it is")
    s.type_code(s.code() + "%" + evil)
    s.type_code(s.code().replace("\\end", evil + "\n\\end"))    # goes into the message, too
    eq(s.page.locator("#canvas img, #paint img, #inspector img, #codemsg img").count(), 0, "it stays text")
    ok(evil.replace(" ", "") in re.sub(r"\s", "", s.page.locator("[data-node=a]").text_content()), "and is shown")
    s.page.locator("#discard").click()


def check_import(s, shots):
    p = s.page
    s.load(FIXTURE)
    for status, accept in (("approximate", False), ("approximate", True), ("matched", None), ("render-only", None), ("surprise", None)):
        Stub.status = status
        s.load(FIXTURE)
        s.type_code(FOREIGN)
        eq(s.scene(), FIXTURE, "foreign code leaves the canvas alone")
        depth = s.undo_depth()
        p.locator("#import").click()
        p.wait_for_selector("#importmsg:not([hidden])")
        ok("Importing" in p.locator("#importmsg").inner_text(), "progress shown")
        if status == "approximate":
            p.wait_for_selector("#review[open]")
            eq(p.locator("#review img").count(), 3, "original, result, overlay")
            eq(s.scene(), FIXTURE, "nothing changes before the decision")
            if not accept and shots:
                p.screenshot(path=str(shots / "import.png"))
            p.locator("#accept" if accept else "#reject").click()
        p.wait_for_function("() => !job && !/^Importing/.test(document.querySelector('#importmsg span').textContent)")
        note = p.locator("#importmsg").text_content()
        if accept or status == "matched":
            eq(s.scene(), IMPORTED, f"{status}: applied")
            eq(s.undo_depth(), depth + 1, "import is one undo step")
            ok(("Approximate" if accept else "Matched") in note, note)
            p.locator("#undo").click()
        else:
            ok("unchanged" in note, f"{status}: {note}")
            eq(s.code(), FOREIGN, "the pasted code is still there")
        eq(s.scene(), FIXTURE, f"{status}: canvas as before")
        p.locator("#tab-code").click()
        p.locator("#importstop").click()
    # a scene our own validator refuses is never applied, whatever the server calls it
    Stub.status, Stub.result_scene = "matched", {"version": 1, "nodes": [{"id": "A"}], "edges": []}
    s.type_code(FOREIGN + " ")
    p.locator("#import").click()
    p.wait_for_function("() => /unusable/.test(document.querySelector('#importmsg').textContent)")
    eq(s.scene(), FIXTURE, "invalid result refused")
    Stub.result_scene = IMPORTED
    p.locator("#importstop").click()
    p.locator("#discard").click()


def check_nothing_is_lost(s):
    """Each of these lost work before; see the review of December 2026."""
    p = s.page
    other = {"version": 1, "nodes": [{"id": "z", "shape": "circle", "x": 0, "y": 0, "draw": "#000000"}], "edges": []}
    def importing(scene):
        s.load(FIXTURE)
        s.type_code(FOREIGN)
        Stub.status, Stub.result_scene, Stub.hold = "matched", scene, True
        p.locator("#import").click()
        p.wait_for_timeout(300)
    def arrive():
        Stub.hold = False
        p.wait_for_function("() => !job")
    # Examples, New, Open and "Show canvas code" replace pasted text; Undo brings it back
    for act in ("document.querySelector('#examples').value = 'cash'; document.querySelector('#examples').dispatchEvent(new Event('change'))",
                "document.querySelector('#new').click()", "document.querySelector('#discard').click()"):
        s.load(FIXTURE)
        s.type_code(FOREIGN)
        s.js(act)
        ok(s.code() != FOREIGN, "replaced")
        s.js("undo()")
        eq((s.scene(), s.code()), (FIXTURE, FOREIGN), "undo: canvas and text")
        s.js("redo()")
        ok(s.code() != FOREIGN, "redo")
    # the import arrives in the middle of a drag
    importing(other)
    n = s.scene()["nodes"][0]
    p.mouse.move(*s.at(n["x"], n["y"]))
    p.mouse.down()
    p.mouse.move(*s.at(n["x"] + 20, n["y"] + 20), steps=4)
    arrive()
    p.mouse.move(*s.at(n["x"] + 30, n["y"] + 30), steps=4)
    p.mouse.up()
    eq(s.scene(), other, "import during a drag")
    s.js("undo()")
    eq((s.scene(), s.code()), (FIXTURE, FOREIGN), "undo after import: canvas and source")
    # ... and while a label is being typed on the canvas, with and without a node of that name
    for scene in (other, {**FIXTURE, "edges": []}):
        importing(scene)
        n = s.scene()["nodes"][0]
        s.js(f"select(['{n['id']}'])")
        s.js("openInline()")
        p.keyboard.type("Mine")
        arrive()
        eq(s.scene(), scene, "import while typing a label")
        ok(p.locator("#inline").is_hidden(), "editor closed")
        s.click(200, 200)
    # Stop really stops, and a reload does not lose a running import
    importing(other)
    before = Stub.cancelled
    p.locator("#importstop").click()
    p.wait_for_timeout(200)
    eq(Stub.cancelled, before + 1, "server told to stop")
    importing(other)
    p.reload()
    p.wait_for_function("() => job")
    arrive()
    eq(s.scene(), other, "import survives a reload")
    p.locator("#importstop").click()
    Stub.result_scene = IMPORTED
    # signs that TeX reserves, typed in the inspector
    for typed, want in (("Profit & Loss", "Profit \\& Loss"), ("5% of #1", "5\\% of \\#1"), ("a \\& b", "a \\& b")):
        s.load(FIXTURE)
        s.js("select([scene.nodes[0].id])")
        box = p.locator("#inspector input.code").first
        box.click()
        box.fill("")
        p.keyboard.type(typed)
        s.click(200, 200)
        eq(s.scene()["nodes"][0]["label"], want, "typed label")
    s.load(FIXTURE)
    s.js("select([scene.nodes[0].id])")
    p.locator("#inspector input.code").first.click()
    p.keyboard.type("x {y")
    s.click(200, 200)
    eq(s.scene(), FIXTURE, "an unusable label leaves the old one")
    # characters pdflatex does not have
    for label, fine in (("سلام", False), ("α", False), ("≤ 5", False), ("Größe 5€ x²", True), ("$\\alpha$", True)):
        eq("will not compile" not in s.js(f"labelHint({json.dumps(label)})"), fine, label)
    # a line across a node does not catch the mouse, a line on a backdrop does
    def box(i, x, w=10): return {"id": i, "shape": "rectangle", "x": x, "y": 0, "minw": w, "minh": w, "draw": "#000000"}
    s.load({"version": 1, "nodes": [box("a", 0), box("m", 40), box("b", 80)], "edges": [{"from": "a", "to": "b"}]})
    s.click(40, 0)
    eq(s.js("[[...selNodes], [...selEdges]]"), [["m"], []], "node under a line")
    s.click(60, 0)
    eq(s.js("[[...selNodes], [...selEdges]]"), [[], [0]], "line next to it")
    s.load({"version": 1, "nodes": [box("back", 40, 120), box("a", 0), box("b", 80)], "edges": [{"from": "a", "to": "b"}]})
    s.click(40, 0)
    eq(s.js("[[...selNodes], [...selEdges]]"), [[], [0]], "line on a backdrop")
    # our own .tex file
    s.load(other)
    s.type_code(wrap_document(to_tikz(FIXTURE)))
    eq(s.scene(), FIXTURE, "own document read back")
    # a click in an old tab does not overwrite what another tab saved
    q = p.context.new_page()
    q.goto(p.url)
    q.evaluate(f"replaceScene({json.dumps(other)})")
    q.wait_for_timeout(200)
    s.click(200, 200)
    q.reload()
    eq(q.evaluate("scene"), other, "the other tab's work")
    ok("another tab" in p.locator("#toast").inner_text(), "warned")
    q.close()


def check_preview(s):
    p = s.page
    s.load(FIXTURE)
    p.locator("#tab-preview").click()
    p.wait_for_selector("#preview img")
    Stub.tex_error = True
    s.js("commit(s => { s.nodes[0].label = 'x\\\\foo'; })")
    p.wait_for_selector("#preview pre.log")
    log = p.locator("#preview pre.log").inner_text()
    ok("Undefined control sequence" in log and "noise" not in log.replace("more noise", ""), f"relevant lines only: {log!r}")
    Stub.tex_error = False
    p.locator("#tab-code").click()


def check_persistence(s):
    s.load(FIXTURE)
    s.type_code("half finished")
    s.page.reload()
    s.page.wait_for_timeout(500)
    eq((s.scene(), s.code()), (FIXTURE, "half finished"), "autosave keeps scene and draft")
    s.page.locator("#discard").click()
    with s.page.expect_download() as d:
        s.page.locator("#tex").click()
    eq(Path(d.value.path()).read_text(encoding="utf-8"), wrap_document(to_tikz(FIXTURE)), ".tex download")
    with s.page.expect_download() as d:
        s.page.locator("#save").click()
    saved = d.value.path()
    eq(json.loads(Path(saved).read_text(encoding="utf-8")), FIXTURE, ".json download")
    s.page.locator("#new").click()
    s.page.locator("#file").set_input_files(str(saved))
    s.page.wait_for_function("() => scene.nodes.length === 5")
    eq(s.scene(), FIXTURE, "open .json")


def export(s, kind):
    s.page.locator("#export").click()
    with s.page.expect_download() as d:
        s.page.locator("#" + kind).click()
    return d.value.suggested_filename, Path(d.value.path()).read_bytes()


def pixels(s, data):
    """Width, height, and the colours at the corner and in the middle of a PNG, read by the browser."""
    return s.js("(async () => { const i = new Image(); i.src = 'data:image/png;base64," + base64.b64encode(data).decode() + """'; await i.decode();
      const c = document.createElement('canvas'); c.width = i.width; c.height = i.height;
      const g = c.getContext('2d', { willReadFrequently: true }); g.drawImage(i, 0, 0);
      return [i.width, i.height, [...g.getImageData(0, 0, 1, 1).data], [...g.getImageData(i.width >> 1, i.height >> 1, 1, 1).data]]; })()""")


def check_export(s, shots):
    p, svg = s.page, "{http://www.w3.org/2000/svg}"
    p.locator("#export").click()
    p.locator("#svg").click()
    ok("nothing" in p.locator("#toast").inner_text(), "an empty sheet is not exported")

    box = {"id": "a", "shape": "rectangle", "x": 100, "y": 50, "minw": 40, "minh": 20, "draw": "#FF0000", "fill": "#00FF00", "width": "ultra thick"}
    s.load({"version": 1, "nodes": [box], "edges": []})
    margin, line = 4 * 25.4 / 72.27, 1.6 * 25.4 / 72.27              # mm
    want = (40 + line + 2 * margin, 20 + line + 2 * margin)
    seen = []
    for zoom in (0.2, 3):                                            # zoom, selection and grid leave no trace
        s.js(f"view.z = {zoom}, select(['a'])")
        name, data = export(s, "svg")
        seen.append(data)
    eq((name, seen[0] == seen[1]), ("figure.svg", True), "the same picture at every zoom")
    root = ET.fromstring(data)
    eq([e.tag for e in root], [svg + "rect"], "the shape and nothing else")
    for key, mm in zip(("width", "height"), want):
        ok(abs(float(root.get(key)[:-2]) - mm) < 0.01, f"tight {key}: {root.get(key)}, expected {mm:.3f}mm")
    name, data = export(s, "png")
    w, h, corner, middle = pixels(s, data)
    eq((name, w, h), ("figure.png", math.ceil(want[0] * 12), math.ceil(want[1] * 12)), "PNG at 3x")
    eq((corner, middle), ([255, 255, 255, 255], [0, 255, 0, 255]), "white paper, green box")

    s.load(FIXTURE)
    root = ET.fromstring(export(s, "svg")[1])
    ok("not exact" in p.locator("#toast").inner_text(), "says that labels are not exact")
    texts = ["".join(e.itertext()) for e in root.iter(svg + "text")]
    ok("Start" in texts, f"labels are there: {texts}")
    ok(all(e.get("font-family").endswith("serif") for e in root.iter(svg + "text")), "generic serif as a fallback")
    if shots:
        (shots / "export.png").write_bytes(export(s, "png")[1])
        (shots / "export.svg").write_bytes(export(s, "svg")[1])

    evil = "</text><script>alert(1)</script><image href=\"http://example.com/x\"/>\x01"
    s.load({"version": 1, "nodes": [dict(box, label=evil.replace("\x01", "")), {"id": "b", "shape": "circle", "x": 0, "y": 0, "label": "\\parbox{20mm}{<b onload='x'>}"}],
            "edges": [{"from": "a", "to": "b", "label": evil.replace("\x01", "")}]})
    s.js("scene.nodes[0].label = scene.nodes[0].label + String.fromCharCode(1), labelCache.clear(), renderCanvas()")
    root = ET.fromstring(export(s, "svg")[1])                        # well-formed, or this raises
    eq({e.tag.replace(svg, "") for e in root.iter()} - {"rect", "g", "text", "path", "polygon"}, {"svg"}, "labels stay text")
    ok(not any("href" in k or k.startswith("on") for e in root.iter() for k in e.attrib), "no references, no handlers")
    eq(export(s, "png")[1][:4], b"\x89PNG", "and the PNG is made")

    p.locator("#export").click()
    p.keyboard.press("Escape")
    ok(p.locator("#exportmenu").is_hidden(), "Escape closes the menu")


def check_tex_files(s):
    p = s.page

    def put(name, text):
        p.locator("#file").set_input_files({"name": name, "mimeType": "", "buffer": text.encode()})
        p.wait_for_timeout(300)
    put("rates.v2.tex", wrap_document(to_tikz(FIXTURE)))
    eq((s.scene(), s.undo_depth()), (FIXTURE, 1), "our .tex file opens in one step")
    with p.expect_download() as d:
        p.locator("#tex").click()
    eq((d.value.suggested_filename, Path(d.value.path()).read_text("utf-8")), ("rates.v2.tex", wrap_document(to_tikz(FIXTURE))), "and is written back the same")
    eq(export(s, "svg")[0], "rates.v2.svg", "pictures are named after it")
    s.load({"version": 1, "nodes": [], "edges": []})
    put("paper.tex", "\\documentclass{article}\n\\begin{document}\nText\n" + to_tikz(FIXTURE) + "\\end{document}\n")
    eq(s.scene(), FIXTURE, "our picture inside a paper")
    ok("Only the picture" in p.locator("#toast").inner_text(), "says that the rest stays behind")
    put("other.tex", FOREIGN)
    eq((s.scene(), s.code()), (FIXTURE, FOREIGN), "foreign TikZ is shown, the canvas stays")
    ok(p.locator("#codemsg").is_visible(), "with a message")
    p.locator("#undo").click()
    eq((s.scene(), s.code()), (FIXTURE, to_tikz(FIXTURE)), "undo takes it away")
    p.locator("#new").click()
    s.load(FIXTURE)
    eq(export(s, "svg")[0], "figure.svg", "a new sheet has no name")


def check_alone(s, asked):
    """The page without its server. asked(): the paths requested so far."""
    p, start = s.page, asked()
    foot = p.locator("#foot").inner_text()
    ok("stay in this browser" in foot and "preview" in foot and "import" in foot, foot)
    eq(p.locator("#foot a").get_attribute("href"), "https://github.com/hamedkhalilian/tikz-studio", "link to the local version")
    p.keyboard.press("r")
    s.drag((-50, 30), (-20, 20))
    p.keyboard.type("$x$")
    p.keyboard.press("Enter")
    ok("$x$" in s.code(), "canvas to code")
    s.type_code(to_tikz(FIXTURE))
    eq(s.scene(), FIXTURE, "code to canvas")
    s.type_code(FOREIGN)
    ok(p.locator("#import").is_hidden() and "local version" in p.locator("#codemsg").inner_text(), "import: says what is missing")
    p.locator("#tab-preview").click()
    ok("local version" in p.locator("#preview").inner_text(), "preview: says what is missing")
    p.locator("#tab-code").click()
    for _ in range(3):
        s.js("window.dispatchEvent(new Event('focus'))")
    p.wait_for_timeout(300)
    eq(asked(), start, "no request after loading")
    p.reload()
    p.wait_for_timeout(300)
    eq((s.scene(), s.code()), (FIXTURE, FOREIGN), "autosave")
    p.locator("#discard").click()
    p.locator("#new").click()
    s.js("undoStack.length = 0")
    check_tex_files(s)
    p.locator("#new").click()
    s.js("view.z = 1, 0")
    check_export(s, None)
    return asked()[len(start):]


def check_keyboard(s):
    p = s.page
    s.load(FIXTURE)
    p.locator("#canvas").focus()
    p.keyboard.press("Tab")
    p.keyboard.press("Enter")
    eq(s.js("[...selNodes]"), ["start"], "Tab and Enter select a node")
    p.keyboard.press("ArrowLeft")
    eq(s.node("start")["x"], -5, "arrow keys move it")
    eq(s.js("document.activeElement.getAttribute('data-node')"), "start", "focus survives redrawing")
    p.keyboard.press("Enter")
    p.keyboard.type("Begin")
    p.keyboard.press("Enter")
    eq(s.node("start")["label"], "Begin", "label edited in place")
    s.js("select(), 0")


def check_diamond_label_place_and_overlaps(s):
    p = s.page
    s.load({"version": 1, "nodes": [], "edges": []})
    chip = p.locator("#clashes")
    p.keyboard.press("d")
    s.drag((-20, 10), (20, -10))
    p.keyboard.type("Good?")
    p.keyboard.press("Enter")
    eq(s.scene()["nodes"], [{"id": "n1", "shape": "diamond", "aspect": 20, "x": 0, "y": 0, "draw": "#1F3A5F", "minw": 40, "minh": 20, "label": "Good?"}], "a diamond")
    ok("\\node[diamond, aspect=2, draw=" in s.code(), "in the code")
    eq(s.js("hitNode({x: 17, y: 8}, null, true)"), None, "its corners are free")
    ok(chip.is_hidden(), "nothing overlaps")

    ends = {"draw": "#000000", "minw": 10, "minh": 10, "shape": "rectangle"}
    base = {"version": 1, "nodes": [{"id": "a", "x": -50, "y": 0, **ends}, {"id": "b", "x": 50, "y": 0, **ends}],
            "edges": [{"from": "a", "to": "b", "arrow": "->", "label": "yes"}]}
    s.load(base)
    y = s.js("edgeGeometry(scene.edges[0], nodeById('a'), nodeById('b')).label.y")
    s.drag((0, y), (-22, y))
    eq(s.scene()["edges"][0].get("pos"), 25, "the label slides along the arrow")
    ok("node[pos=0.25, auto] {yes}" in s.code(), "position in the code")
    eq(s.js("[...selEdges]"), [0], "and the arrow is selected")
    s.drag((-22.5, y), (-22, -y))
    e = s.scene()["edges"][0]
    eq((e["from"], e["to"], e["arrow"], e["pos"]), ("b", "a", "<-", 75), "over to the other side; the arrow still points at b")
    s.drag((-22.5, -y), (0, y))
    e = s.scene()["edges"][0]
    eq((e["from"], e["arrow"], "pos" in e), ("a", "->", False), "and back to the middle")
    p.locator("#undo").click()
    p.locator("#undo").click()
    p.locator("#undo").click()
    eq(s.scene(), base, "each move is one step of undo")
    s.js("commit(s => { s.edges[0].pos = 30; }), commit(s => { delete s.edges[0].label; })")
    eq(s.scene()["edges"], [{"from": "a", "to": "b", "arrow": "->"}], "no label, no position")

    # tips and line styles
    s.js("select([], [0])")
    end, start = (p.get_by_role("group", name=x) for x in ("End tip", "Start tip"))
    end.get_by_role("button", name="Hook to the left").click()
    eq(s.scene()["edges"], [{"from": "a", "to": "b", "arrow": "->", "endtip": "hookleft"}], "a hook")
    start.get_by_role("button", name="Bar").click()
    ok("\\draw[{Bar}-{Hooks[left]}] (a) -- (b);" in s.code(), "both ends, each its own")
    p.get_by_role("button", name="Label on other side").click()
    e = s.scene()["edges"][0]
    eq((e["from"], e["starttip"], e["endtip"]), ("b", "hookleft", "bar"), "every tip stays at its shape")
    p.locator("#undo").click()
    p.get_by_role("button", name="Plain line").click()
    eq(s.scene()["edges"], [{"from": "a", "to": "b"}], "no arrow, no tips")
    p.get_by_label("Style").select_option("double")
    p.get_by_role("button", name="Arrow at the end").click()
    ok("\\draw[-{Implies}, double] (a) -- (b);" in s.code(), "a double arrow")
    eq(p.locator("#world .edge .tip").count(), 1, "with its own tip")
    p.get_by_label("Style").select_option("dotted")
    eq(s.scene()["edges"], [{"from": "a", "to": "b", "arrow": "->", "dash": "dotted"}], "dotted")

    # overlaps: reported, shown one by one, and the label finds a free place
    s.load({**base, "nodes": base["nodes"] + [{"id": "c", "x": 0, "y": 13, **ends, "minw": 20, "minh": 20}]})
    eq(chip.inner_text(), "1 overlap", "a label on a box")
    chip.click()
    eq(s.js("[...selEdges]"), [0], "a click shows which")
    p.get_by_role("button", name="Free spot for label").click()
    ok(chip.is_hidden(), "and the label found a free place")
    frame = {"id": "f", "x": 0, "y": 0, "shape": "rectangle", "fill": "#EEEEEE", "minw": 150, "minh": 60}
    s.load({**base, "nodes": [frame] + base["nodes"]})
    ok(chip.is_hidden(), "a frame around the figure is meant so")
    s.load({**base, "nodes": base["nodes"] + [{"id": "c", "x": 20, "y": 0, **ends}]})
    eq(chip.inner_text(), "1 overlap", "an arrow through a box")
    s.load({"version": 1, "nodes": [], "edges": []})


def check_points_and_lines(s):
    p = s.page
    s.load({"version": 1, "nodes": [], "edges": []})
    shape = lambda: ([(n["id"], n["shape"], n["x"], n["y"]) for n in s.scene()["nodes"]], [(e["from"], e["to"], e.get("arrow")) for e in s.scene()["edges"]])
    p.keyboard.press("l")
    for at in ((-40, 0), (0, 0), (-20, 25), (-40, 0)):                # click, click, click: closed again
        s.click(*at)
    eq(s.js("tool"), "select", "a click on something that is there ends the line")
    eq(shape(), ([("p1", "point", -40, 0), ("p2", "point", 0, 0), ("p3", "point", -20, 25)], [("p1", "p2", None), ("p2", "p3", None), ("p3", "p1", None)]), "a triangle")
    ok("\\coordinate (p1) at (-4,0);" in s.code() and "\\draw[line cap=round] (p1) -- (p2);" in s.code(), "in the code")
    s.drag((-20, 25), (-20, 35))
    eq(s.node("p3")["y"], 35, "a corner moves, and its two lines with it")
    s.js("select([], [0])")
    p.keyboard.press("Delete")
    eq(len(s.scene()["nodes"]), 3, "points in use stay")
    s.js("select([], [0, 1])")
    p.keyboard.press("Delete")
    eq(s.scene()["nodes"], [], "unused ones go with their last line")

    p.keyboard.press("p")
    s.click(20, 0), s.click(50, 0)
    p.keyboard.press("Escape")
    dot = {"shape": "circle", "y": 0, "minw": 2, "minh": 2, "pad": 0, "fill": "#000000"}
    eq(s.scene()["nodes"], [{"id": "n1", "x": 20, **dot}, {"id": "n2", "x": 50, **dot}], "dots")
    p.keyboard.press("g")
    s.drag((20, 0), (20, 30))
    eq(shape()[1], [("n1", "p1", "->")], "an arrow to an empty place")
    s.drag((20, 30), (50, 0))                                       # its selected end, over to the other dot
    eq((shape()[1], len(s.scene()["nodes"])), ([("n1", "n2", "->")], 2), "its free end finds the other dot")

    # one text above, one below
    p.keyboard.press("Enter")
    p.keyboard.type("$f$")
    p.keyboard.press("Enter")
    p.get_by_label("Other side").fill("$g$")
    p.keyboard.press("Enter")
    ok("node[midway, auto] {$f$} node[midway, auto, swap] {$g$}" in s.code(), "a text on each side")
    y = s.js("edgeGeometry(scene.edges[0], nodeById('n1'), nodeById('n2')).label2.y")
    ok(y < 0, "the second one below")
    s.drag((35, y), (27.5, y))
    eq((s.scene()["edges"][0]["pos"], s.scene()["edges"][0]["label"]), (25, "$f$"), "they slide together")
    s.drag((27.5, y), (27.5, -y))
    eq((s.scene()["edges"][0]["label"], s.scene()["edges"][0]["label2"]), ("$g$", "$f$"), "and change places")
    s.js("commit(s => { delete s.edges[0].label; })")
    e = s.scene()["edges"][0]
    eq((e["from"], e["arrow"], e["label"], e["pos"]), ("n2", "<-", "$f$", 75), "the one that is left stays below")
    s.load({"version": 1, "nodes": [], "edges": []})


def check_curves(s):
    p = s.page
    s.load({"version": 1, "nodes": [], "edges": []})
    p.keyboard.press("b")
    s.drag((-40, 30), (20, -20))
    c = s.scene()["curves"][0]
    eq((len(c["points"]), c["closed"], s.js("[...selCurves]")), (6, True, [0]), "a round shape, selected")
    ok(" plot[smooth cycle, tension=0.7] coordinates {(2,0.5)" in s.code(), "in the code")
    s.drag((20, 5), (40, 15))
    eq(s.scene()["curves"][0]["points"][0], [40, 15], "a dot is pulled")
    mid = s.js("curvePoint(curveSegments(scene.curves[0])[2], 0.5)")
    s.drag((mid["x"], mid["y"]), (-60, 35))
    c = s.scene()["curves"][0]
    eq((len(c["points"]), c["points"][3]), (7, [-60, 35]), "a small dot becomes a new one")
    x, y = s.at(-60, 35)
    p.mouse.dblclick(x, y)
    eq(len(s.scene()["curves"][0]["points"]), 6, "a double click removes it")
    before = s.scene()["curves"][0]["points"]
    s.js("commit(s => { s.curves[0].fill = '#E8EDF4'; s.nodes.push({id: 'a', shape: 'rectangle', x: -10, y: 5, draw: '#000000', minw: 10, minh: 10}); })")
    s.drag((-25, 5), (-15, 10))
    eq(s.scene()["curves"][0]["points"], [[x + 10, y + 5] for x, y in before], "moved by its area")
    s.click(-10, 5)
    eq(s.js("[[...selNodes], [...selCurves]]"), [["a"], []], "the box on it is picked first")
    p.keyboard.press("Control+a")
    p.keyboard.press("ArrowRight")
    eq((s.scene()["curves"][0]["points"][0][0], s.node("a")["x"]), (before[0][0] + 15, -5), "everything moves together")
    p.keyboard.press("Control+d")
    eq((len(s.scene()["curves"]), len(s.scene()["nodes"])), (2, 2), "and is duplicated together")
    p.keyboard.press("Delete")
    eq((len(s.scene()["curves"]), len(s.scene()["nodes"])), (1, 1), "the copy is deleted")
    s.js("select([], [], [0])")
    p.get_by_label("Closed").uncheck()
    p.get_by_role("group", name="End tip").get_by_role("button", name="Curved").click()
    ok("\\draw[-{To}, draw=" in s.code() and "plot[smooth, " in s.code(), "open, with a tip")
    whole = s.scene()
    eq(from_tikz(s.code()), whole, "Python reads the same")
    eq(s.js("document.querySelectorAll('.ln.hl').length"), 1, "its line is marked in the code")
    p.reload()
    p.wait_for_function("() => server.ok")
    eq(s.scene(), whole, "still there after a reload")
    ok(s.js("picture().svg.querySelectorAll('path').length") >= 2, "exported")
    s.js("select([], [], [0])")
    p.keyboard.press("Delete")
    ok("curves" not in s.scene(), "gone")
    s.load({"version": 1, "nodes": [], "edges": []})


def check_free_ways_and_turns(s):
    """A direction at each end, looseness, corners, opacity, turned and scaled nodes, handles."""
    p = s.page
    box = lambda i, x, y, **k: {"id": i, "shape": "rectangle", "x": x, "y": y, "draw": "#000000", "minw": 20, "minh": 10, **k}
    put = lambda name, text: (p.get_by_label(name, exact=True).fill(text), p.keyboard.press("Enter"))
    edge = lambda: s.scene()["edges"][0]
    s.load({"version": 1, "nodes": [box("a", -40, 0), box("b", 40, 0)], "edges": [{"from": "a", "to": "b", "arrow": "->"}]})
    s.js("select([], [0])")
    p.get_by_role("button", name="Free curve: a direction at each end").click()
    eq(edge(), {"from": "a", "to": "b", "arrow": "->", "out": 30, "in": 150}, "from a straight line: a swing to the left")
    put("Leaves at", "90")
    put("Arrives at", "180")
    put("Swing", "1,5")
    ok("(a) to[out=90, in=180, looseness=1.5] (b);" in s.code(), "in the code")
    put("Arrives at", "181")
    ok("180" in p.locator("#inspector").inner_text(), "too far round: explained")
    p.keyboard.press("Escape")
    x, y = s.handle("out")
    s.drag((x, y), (-40, -30))
    eq(edge()["out"], -90, "the handle sets the direction")
    ok(edge()["loose"] != 1.5, "and the swing")
    p.get_by_role("button", name="Reverse").click()
    eq((edge()["out"], edge()["in"]), (180, -90), "told from the other end")
    p.get_by_role("button", name="Right angle: across first").click()
    ok(not {"out", "in", "loose"} & set(edge()), "a right angle has no directions")
    put("Corners", "3")
    ok("rounded corners=3pt" in s.code(), "but corners")
    p.get_by_label("Label", exact=True).fill("x")
    p.get_by_label("Label side").select_option("above")
    ok("node[midway, above] {x}" in s.code(), "a text above, whatever the line does")
    p.get_by_role("button", name="Label on other side").click()
    eq(edge()["place"], "below", "over to the other side")
    p.get_by_label("Label", exact=True).fill("")
    ok("place" not in edge(), "gone with its text")
    put("End gap", "2,5")
    p.get_by_role("button", name="Reverse").click()
    eq((edge()["gapend"], "shorten >=2.5pt" in s.code()), (2.5, True), "a gap at the end")
    put("End gap", "")
    ok("gapend" not in edge(), "closed again")
    p.get_by_role("button", name="Reverse").click()
    put("Opacity", "40")
    eq((edge()["rounded"], edge()["opacity"]), (3, 40), "stored")
    p.get_by_label("Label", exact=True).fill("x")
    ok("opacity" not in edge(), "a label would fade, too: full colour again")
    p.keyboard.press("Escape")
    p.get_by_label("To", exact=True).select_option("b")
    p.get_by_role("button", name="Free loop: a direction at each end").click()
    eq((edge()["out"], edge()["in"], "loop" in edge()), (105, 75, False), "the loop as it was, now with directions")
    ok("to[out=105, in=75, loop]" in s.code(), "in the code")
    p.get_by_label("To", exact=True).select_option("a")
    eq(from_tikz(s.code()), s.scene(), "code and canvas agree")

    s.load({"version": 1, "nodes": [box("a", 0, 0, fill="#E6C891", minw=60, label="$x$")], "edges": []})
    s.click(0, 0)
    ok(p.locator("[data-handle=e]").count(), "handles to resize")
    put("Turn", "90")
    eq((s.node("a")["rotate"], p.locator("[data-handle=e]").count()), (90, 0), "turned: none")
    p.keyboard.press("Escape")
    p.keyboard.press("Escape")
    s.js("select()")
    s.click(0, 25)
    eq(s.js("[...selNodes]"), ["a"], "it is picked where it is drawn")
    s.js("select()")
    s.click(25, 0)
    eq(s.js("[...selNodes]"), [], "and not where it was")
    s.click(0, 0)
    put("Scale", "0.5")
    put("Opacity", "30")
    put("Corners", "4")
    p.get_by_label("Style").select_option("double")
    eq({k: v for k, v in s.node("a").items() if k in ("rotate", "scale", "opacity", "rounded", "double")}, {"rotate": 90, "scale": 0.5, "opacity": 30, "rounded": True, "double": True}, "all of it stored")
    p.get_by_label("Fill on").uncheck()
    ok("opacity" not in s.node("a"), "nothing to be transparent")
    put("Turn", "0")
    put("Scale", "1")
    ok(not {"rotate", "scale"} & set(s.node("a")), "the defaults are not stored")
    eq(from_tikz(s.code()), s.scene(), "code and canvas agree")

    curve = lambda: s.scene()["curves"][0]
    s.load({"version": 1, "nodes": [], "edges": [], "curves": [{"points": [[-40, 0], [0, 30], [40, 0]], "draw": "#000000"}]})
    s.js("select([], [], [0])")
    before = s.js("curvePathOf(scene.curves[0], curveSegments(scene.curves[0]))")
    p.get_by_label("Handles").check()
    after = s.js("curvePathOf(scene.curves[0], curveSegments(scene.curves[0]))")
    nums = lambda d: [float(v) for v in re.findall(r"-?[\d.]+", d)]
    ok(max(abs(a - b) for a, b in zip(nums(before), nums(after))) < 0.03, "the same line, now with handles")
    ok(" .. controls (" in s.code(), "in the code")
    h = curve()["handles"][0]
    s.drag(h[:2], (-40, 25))
    eq(curve()["handles"][0][:2], [-40, 25], "a handle is pulled")
    h = curve()["handles"]
    s.drag((0, 30), (0, 40))
    eq((curve()["points"][1], curve()["handles"][0][2:], curve()["handles"][1][:2]), ([0, 40], [h[0][2], h[0][3] + 10], [h[1][0], h[1][1] + 10]), "a point takes its handles with it")
    h = curve()["handles"]
    p.keyboard.press("Shift+ArrowRight")
    eq(curve()["handles"], [[round(v + (k % 2 == 0), 2) for k, v in enumerate(q)] for q in h], "moved as a whole")
    m = s.js("curvePoint(curveSegments(scene.curves[0])[0], 0.5)")
    s.drag((m["x"], m["y"]), (-20, 20))
    eq((len(curve()["points"]), len(curve()["handles"])), (4, 3), "one point more")
    p.mouse.dblclick(*s.at(-20, 20))
    eq((len(curve()["points"]), len(curve()["handles"])), (3, 2), "and one less")
    p.get_by_label("Closed").check()
    eq(curve()["handles"][2], None, "closed by a straight piece")
    p.get_by_label("Closed").uncheck()
    p.get_by_label("Handles").uncheck()
    ok("handles" not in curve(), "smooth again")
    s.js("commit(s => { s.curves[0].tension = 0; })")
    put("Corners", "6")
    eq(curve()["rounded"], 6, "round corners of a straight line")
    eq(from_tikz(s.code()), s.scene(), "code and canvas agree")
    s.load({"version": 1, "nodes": [], "edges": []})


def check_tools_and_hints(s):
    p, tool = s.page, lambda name: s.page.locator(f".tool[data-tool={name}]")
    hint = p.locator("#hint")
    names = ["Select", "Box", "Rounded", "Circle", "Ellipse", "Diamond", "Curve", "Text", "Point", "Line", "Arrow"]
    eq(p.locator("#tools .tool span").all_inner_texts(), names, "every tool shows its name")

    ok(p.locator("#empty li").count() == 3 and hint.is_hidden(), "an empty sheet: three steps, no hint")
    p.get_by_role("button", name="Load the flowchart example").click()
    eq(len(s.scene()["nodes"]), 5, "the button loads the example")
    ok(p.locator("#empty").is_hidden(), "and the steps go")
    p.locator("#undo").click()
    eq(s.scene()["nodes"], [], "which is undoable")

    # one shape, then a label, then an arrow: the hint names each next step
    tool("rounded").click()
    ok("Drag to draw" in hint.inner_text(), "hint for a shape tool")
    ok(p.locator("#tryflow").is_hidden(), "nothing in the way of the first drag")
    s.drag((-50, 30), (-20, 20))
    eq(s.scene()["nodes"], [{"id": "n1", "shape": "rectangle", "x": -35, "y": 25, "draw": "#1F3A5F", "minw": 30, "minh": 10, "rounded": True}], "rounded box")
    eq(s.js("tool"), "select", "one click on a tool: one shape")
    ok("Enter keeps" in hint.inner_text(), "hint while writing")
    p.keyboard.type("Start")
    p.keyboard.press("Enter")
    eq(s.node("n1")["label"], "Start", "written into the shape")
    eq(hint.inner_text(), "Double-click to change the text", "hint afterwards")
    p.keyboard.press("o")
    s.click(20, 25)                                   # by clicking: the standard size
    p.keyboard.press("Escape")
    n2 = s.node("n2")
    eq((n2["rounded"], n2["minw"], n2["minh"]), (True, 30, 10), "O is the shortcut")
    tool("edge").click()
    eq(hint.inner_text(), "Drag from one shape to another, or to an empty place; out and back for a loop", "hint for the arrow")
    eq(p.locator("[data-handle]").count(), 0, "no handles while drawing")
    s.drag((5.5, 25), (-35, 25))                      # from the border of the selected box: not a resize
    eq((s.scene()["edges"], s.node("n2")), ([{"from": "n2", "to": "n1", "arrow": "->"}], n2), "arrow from a selected box")
    ok("label the arrow" in hint.inner_text(), "hint after an arrow")
    tool("edge").click()
    s.click(20, 25)
    ok("Now click where" in hint.inner_text(), "arrow by two clicks: what is next")
    p.keyboard.press("Escape")

    # double click: the tool stays
    tool("circle").dblclick()
    ok(tool("circle").get_attribute("data-locked") is not None, "visibly locked")
    ok("Esc" in hint.inner_text(), "says how to leave")
    for x in (-40, 0, 40):
        s.click(x, -20)
    eq([n["shape"] for n in s.scene()["nodes"][2:]], ["circle"] * 3, "three circles in a row")
    eq(s.js("[tool, locked]"), ["circle", True], "still on")
    p.keyboard.press("Escape")
    eq((s.js("[tool, locked]"), p.locator("[data-locked]").count()), (["select", False], 0), "Esc leaves it")
    tool("edge").dblclick()
    s.drag((-40, -20), (0, -20))
    s.drag((0, -20), (40, -20))
    eq(len(s.scene()["edges"]), 3, "several arrows")
    tool("edge").click()
    eq(s.js("[tool, locked]"), ["edge", False], "a single click unlocks")
    p.keyboard.press("Shift+R")
    eq(s.js("[tool, locked]"), ["rectangle", True], "Shift and the key lock, too")
    p.keyboard.press("v")
    eq(s.js("[tool, locked]"), ["select", False], "another tool")

    # five shapes later the hint for shapes is gone, also after a reload
    p.keyboard.press("r")
    ok(hint.is_hidden(), "learnt")
    p.reload()
    p.wait_for_function("() => server.ok")
    p.keyboard.press("r")
    ok(hint.is_hidden(), "still learnt")

    # the hint never lies on the figure: top, else bottom, else not at all
    def bar(i, y): return {"id": i, "shape": "rectangle", "x": 0, "y": y, "minw": 80, "minh": 8, "draw": "#000000"}
    s.js("learnt = {}")
    s.load({"version": 1, "nodes": [bar("a", 0), bar("b", -90)], "edges": []})
    s.js("view.z = 1; view.x = canvas.clientWidth / 2; view.y = 25; setTool('edge'); renderCanvas()")
    eq(hint.get_attribute("data-at"), "bottom", "moves out of the way")
    s.js("view.y = canvas.clientHeight / 2; setTool('edge'); renderCanvas()")
    eq((hint.is_visible(), hint.get_attribute("data-at")), (True, "top"), "back at the top")
    s.js("nodeById('b').y = -Math.round((canvas.clientHeight - 55) / 4); view.y = 25; renderCanvas()")
    ok(hint.is_hidden(), "no free place: no hint")


# ---------------------------------------------------------------- geometry
PT_MM = 25.4 / 72                                     # PDF points
MARK = "\\fill[fill={rgb,255:red,1;green,2;blue,3}] (0,0) rectangle (0.1,0.1);\n"


def geometry_scenes():
    def n(i, x, y, shape="rectangle", **kw):
        return {"id": i, "shape": shape, "x": x, "y": y, "draw": "#000000", **kw}
    shapes = [n("a", 0, 0, label="$x_i^2$"), n("b", 45, 13, "circle", label="Valuation"), n("c", 88, -9, "ellipse", label="Compute $\\Delta r_t$", width="ultra thick"),
              n("d", 20, 45, minw=40, minh=7, rounded=True, width="very thick"), n("e", 80, 40, "ellipse", minw=9, minh=30, label="AVATAR")]
    fan = [{"from": a, "to": b, "arrow": w, "bend": v, "width": lw, "label": "$f_1$"} for a, b, w, v, lw in
           [("a", "b", "->", 30, "thick"), ("b", "c", "<->", -60, "ultra thick"), ("c", "e", "<-", 90, "very thin"), ("d", "e", "->", -5, "semithick"), ("a", "d", "<->", 45, "very thick")]]
    straight = [{"from": a, "to": b, "arrow": w, "label": "yes"} for a, b, w in [("a", "b", "->"), ("b", "c", "<-"), ("c", "e", "<->"), ("d", "b", "->"), ("e", "a", "->")]] + [{"from": "a", "to": "d"}]
    rng = random.Random(3)
    ring = [n(f"r{k}", round(50 * math.cos(k)), round(50 * math.sin(k)), rng.choice(["circle", "rectangle", "ellipse"]), label=rng.choice(["$\\sigma$", "No", "Reject \\& log", "\\textbf{Wide label}"])) for k in range(6)]
    spokes = [{"from": f"r{a}", "to": f"r{b}", "arrow": "->", "bend": v, "label": "retry"} for a, b, v in [(0, 1, 15), (1, 2, -25), (2, 3, 50), (3, 4, -75), (4, 5, 10), (5, 0, -40), (0, 3, 20)]]
    gems = [n("a", 0, 0, "diamond", label="Good?"), n("b", 60, 25, "diamond", aspect=20, label="More data?", width="ultra thick"),
            n("c", 70, -30, "diamond", aspect=7, minw=40, minh=20, label="$x$"), n("d", 0, -45, label="Stop")]
    fixed = [{"from": a, "to": b, "label": "wide text", "place": where, "pos": t, **more} for a, b, where, t, more in (("a", "b", "above", 50, {"label2": "low"}), ("b", "c", "left", 30, {"label2": "x", "width": "ultra thick"}), ("c", "d", "below", 70, {"bend": 30}), ("d", "a", "right", 50, {}), ("d", "d", "left", 50, {"loop": "left"}))]
    for e in fixed:
        if e["pos"] == 50:
            del e["pos"]
    places = [{"from": a, "to": b, "arrow": w, "label": "yes", "pos": t, **({"bend": v} if v else {})} for a, b, w, v, t in
              [("a", "b", "->", 0, 25), ("b", "c", "<-", 0, 80), ("c", "a", "<->", 30, 15), ("d", "a", "->", -70, 35), ("d", "c", "->", 90, 90), ("b", "d", "->", 20, 5), ("a", "d", "->", 0, 95)]]
    free = {"version": 1, "nodes": [{"id": f"p{k}", "shape": "point", "x": x, "y": y} for k, (x, y) in enumerate([(0, 0), (60, 0), (30, 40), (90, 45)])] + [n("a", 90, 0, label="A")],
            "edges": [{"from": "p0", "to": "p1", "width": "ultra thick", "label": "$f$", "label2": "$g$"}, {"from": "p1", "to": "p2", "width": "ultra thick"}, {"from": "p2", "to": "p0", "bend": 30, "label": "up", "label2": "down", "pos": 30},
                      {"from": "p2", "to": "p3", "arrow": "<->"}, {"from": "p3", "to": "a", "arrow": "->", "bend": -40}, {"from": "a", "to": "p1", "arrow": "->", "label": "x", "label2": "yes"}]}
    blob = {"version": 1, "nodes": [n("a", 0, 0, label="A")], "edges": [], "curves": [
        {"points": [[40, 0], [10, 30], [-30, 25], [-45, -5], [0, -20]], "closed": True, "draw": "#000000", "fill": "#E8EDF4"},
        {"points": [[50, -20], [60, 10], [85, -10], [90, 25]], "tension": 10, "draw": "#000000", "arrow": "<->", "width": "thick"},
        {"points": [[50, 30], [80, 40]], "draw": "#000000", "arrow": "->"}, {"points": [[50, 50], [80, 60]], "draw": "#000000", "arrow": "<->"}, {"points": [[0, 40], [20, 60], [40, 45]], "closed": True, "tension": 0, "fill": "#C0C0C0"}]}
    corners = {"version": 1, "nodes": [n("a", 0, 0, label="A", width=0.65, dashed=True), n("b", 40.5, 20.25, "circle", label="Bxx", width=3), n("c", 80, -15.13, "ellipse", label="Wide", minw=22.22), n("d", 20, -40, "diamond", aspect=20, label="$x$", dash="dotted"),
                                       {"id": "p", "shape": "point", "x": 60, "y": -30.5}, n("m", 0, 20, "circle", minw=1.41, minh=1.41, pad=0)],
               "edges": [{"from": a, "to": b, "arrow": w, "route": r, "label": "yes", "label2": "$g$", "pos": t, "width": lw} for a, b, w, r, t, lw in
                         [("a", "b", "->", "-|", 25, 0.65), ("b", "c", "<->", "|-", 80, 1), ("c", "d", "<-", "-|", 45, "thick"), ("d", "a", "->", "|-", 95, 0.05), ("p", "d", "->", "|-", 70, "thin"), ("m", "p", "<->", "-|", 10, 2)]
                         for lw in [lw if lw != "thin" else 0.5]]}
    loops = {"version": 1, "nodes": corners["nodes"], "edges": [{"from": i, "to": i, "arrow": w, "loop": side, "label": "wide", **({"pos": t} if t != 50 else {}), "width": lw} for i, w, side, t, lw in
             [("a", "->", "above", 50, 0.65), ("a", "<-", "right", 20, "thick"), ("a", "<->", "below", 80, "thick"), ("a", "->", "left", 50, "thick"), ("b", "->", "above", 35, 1.5), ("b", "->", "left", 50, "very thin"),
              ("c", "->", "right", 50, "thick"), ("c", "<->", "below", 50, "thick"), ("d", "->", "above", 60, "thick"), ("d", "->", "right", 50, "thick"), ("p", "->", "above", 50, "thick"), ("m", "->", "left", 50, "thick")]]}
    turned = {"version": 1, "nodes": [n("a", 0, 0, label="Turned", rotate=30), n("b", 60, 20, "ellipse", label="Wide text", rotate=-45.5, width="thick"), n("c", 110, 0, "diamond", aspect=20, label="$x_i$", rotate=120, width="ultra thick"),
                                      n("d", 20, -45, "circle", label="$A$", scale=2, width="very thick"), n("e", 75, -40, label="small", scale=0.5, rotate=90, minw=30, minh=10, pad=8), n("f", 120, -45, minw=20, minh=10, rounded=9.5, fill="#E6C891", opacity=40),
                                      n("g", -30, 50, minw=30, minh=12, rounded=True, scale=1.5, double=True, width="thick"), n("h", 68, 60, "circle", label="$q_f$", double=True), {"id": "t", "shape": "rectangle", "x": 100, "y": 50, "rotate": -60, "scale": 1.4, "label": "only text"}],
              "edges": [{"from": a, "to": b, "arrow": "->", "label": "yes"} for a, b in ("ab", "bc", "de", "ef", "gh", "ca")] + [{"from": a, "to": b, "arrow": "<->", "bend": v, "width": "thick"} for a, b, v in (("a", "d", 30), ("b", "e", -40), ("c", "f", 20), ("e", "c", 60), ("h", "b", 15))]
                       + [{"from": "a", "to": "g", "route": "-|", "rounded": True}, {"from": "b", "to": "h", "route": "|-", "rounded": 9, "arrow": "->"}, {"from": "a", "to": "e", "arrow": "->", "route": "|-", "rounded": 6.5, "width": "thick", "gapstart": 3, "gapend": 2.5},
                          {"from": "a", "to": "b", "out": 90, "in": 180, "arrow": "->", "gapstart": 5, "gapend": 4}, {"from": "h", "to": "a", "gapstart": 8.5}, {"from": "c", "to": "b", "out": 90, "in": 0, "loose": 2, "opacity": 50}, {"from": "d", "to": "e", "out": -60, "in": -120.5, "loose": 0.6, "arrow": "<->", "width": "thick"},
                          {"from": "f", "to": "f", "out": 30, "in": -30, "loose": 4, "arrow": "->"}, {"from": "a", "to": "a", "out": 150, "in": 100, "arrow": "->"}, {"from": "h", "to": "h", "loop": "above", "loose": 5, "arrow": "->"},
                          {"from": "g", "to": "h", "bend": 40, "loose": 2.5, "arrow": "->", "label": "far", "pos": 30}, {"from": "c", "to": "c", "loop": "right", "arrow": "->"}]}
    paths = {"version": 1, "nodes": [n("a", 0, 0, label="A")], "edges": [], "curves": [
        {"points": [[10, 0], [40, 20], [70, 0]], "handles": [[10, 15, 25, 20], [55, 20, 70, 15]], "draw": "#000000", "arrow": "<->", "width": "thick"},
        {"points": [[10, 30], [40, 50], [70, 30], [90, 60]], "handles": [None, [55, 60, 70, 45], None], "draw": "#000000", "arrow": "<->"},
        {"points": [[10, -30], [40, -10], [70, -30]], "handles": [[10, -20, 30, -10], None, [50, -45, 20, -40]], "closed": True, "draw": "#000000", "fill": "#E8EDF4", "opacity": 30},
        {"points": [[10, -60], [40, -40], [70, -60]], "closed": True, "tension": 0, "rounded": True, "draw": "#000000"}, {"points": [[80, -60], [80, -30], [110, -30], [120, -50]], "tension": 0, "rounded": 12.5, "draw": "#000000", "arrow": "->", "opacity": 60},
        {"points": [[80, 0], [110, 0], [110, 20], [80, 20]], "closed": True, "tension": 0, "rounded": 8, "fill": "#C0C0C0"}]}
    return [turned, paths, corners, loops, FIXTURE, free, blob, {"version": 1, "nodes": gems, "edges": places}, {"version": 1, "nodes": gems, "edges": fixed}, {"version": 1, "nodes": shapes, "edges": straight}, {"version": 1, "nodes": shapes, "edges": fan},
            {"version": 1, "nodes": ring, "edges": spokes},
            {"version": 1, "nodes": [n("p", -30, 0, "circle"), n("q", 30, 1, fill="#C0C0C0", minw=1), n("s", 0, 31, label="$C+N$")],
             "edges": [{"from": "p", "to": "q", "bend": -30}, {"from": "p", "to": "s", "arrow": "->", "label": "up"}, {"from": "q", "to": "s", "arrow": "<-", "bend": 60}]}]


def truth(scene, workdir):
    """Node outlines (bounding boxes) and edges as pdflatex draws them, in mm."""
    from pdfminer.converter import PDFPageAggregator
    from pdfminer.layout import LTChar, LTCurve
    from pdfminer.pdfinterp import PDFPageInterpreter, PDFResourceManager
    from pdfminer.pdfpage import PDFPage
    tikz = to_tikz(scene).replace(END, MARK + END)
    (workdir / "t.tex").write_text(wrap_document(tikz), encoding="utf-8")
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "t.tex"], cwd=workdir, check=True, stdout=subprocess.DEVNULL)
    resources = PDFResourceManager()
    device = PDFPageAggregator(resources, laparams=None)                 # no layout guessing: drawing order
    with open(workdir / "t.pdf", "rb") as f:
        PDFPageInterpreter(resources, device).process_page(next(PDFPage.get_pages(f)))
    page = device.get_result()
    objs = [o for o in page if isinstance(o, LTCurve)]
    mark = objs.pop()

    def to_mm(q):
        return (q[0] - mark.x0) * PT_MM, (q[1] - mark.y0) * PT_MM

    def points(o):                                    # ends and control points, or corners of a tip
        return [to_mm(q) for seg in o.original_path for q in seg[1:]]

    paths, nodes, edges = iter(objs), [], []

    def line_and_tips(e):
        line, tips = points(next(paths)), []
        if e.get("double"):
            next(paths)                                                  # the white line inside
        for _ in range({"<->": 2}.get(e.get("arrow"), int("arrow" in e))):
            tip = next(paths)
            tips.append(tip_point(points(tip), tip.linewidth * PT_MM))
        return line, tips
    curves = [line_and_tips(c) for c in scene.get("curves", [])]
    for n in scene["nodes"]:
        if "draw" in n or "fill" in n:
            o = next(paths)
            if n.get("double"):
                next(paths)
            xs, ys = zip(*points(o)) if "rotate" in n else zip(to_mm((o.x0, o.y0)), to_mm((o.x1, o.y1)))
            nodes.append((n["id"], (min(xs), min(ys), max(xs), max(ys))))
    for e in scene["edges"]:
        edges.append(line_and_tips(e))
    ok(next(paths, None) is None, "every path in the PDF accounted for")
    glyphs = [to_mm(o.matrix[4:]) for o in page if isinstance(o, LTChar)]  # baseline origins
    return nodes, curves + edges, glyphs


def tip_point(pts, lw):
    """The tip is a polygon stroked with mitred corners: add the front mitre."""
    front, left, back, right = pts[:4]
    dx, dy = front[0] - back[0], front[1] - back[1]
    d = math.hypot(dx, dy)
    ux, uy = dx / d, dy / d
    ax, ay = front[0] - left[0], front[1] - left[1]
    half = math.acos((ax * ux + ay * uy) / math.hypot(ax, ay))
    m = lw / 2 / math.sin(half)
    return front[0] + ux * m, front[1] + uy * m


def canvas_geometry(s, scene):
    """The same quantities, read back from the SVG elements on the page."""
    s.load(scene)
    raw = s.js("""() => {
      const world = document.getElementById('world').getCTM().inverse(), mm = (x, y) => [x / 4, -y / 4];
      const from = (e, x, y) => { const p = new DOMPoint(x, y).matrixTransform(world.multiply(e.getCTM())); return mm(p.x, p.y); }, box = P => [Math.min(...P.map(p => p[0])), Math.min(...P.map(p => p[1])), Math.max(...P.map(p => p[0])), Math.max(...P.map(p => p[1]))];
      const num = (e, a) => Number(e.getAttribute(a));
      const nodes = [...document.querySelectorAll('.node')].filter(g => g.querySelector('.shape')).map(g => {
        const e = g.querySelector('.shape');
        if (e.tagName === 'polygon') {
          return [g.getAttribute('data-node'), box(e.getAttribute('points').split(' ').map(p => from(e, ...p.split(',').map(Number))))];
        }
        const [x, y, w, h] = e.tagName === 'rect' ? [num(e,'x'), num(e,'y'), num(e,'width'), num(e,'height')]
          : [num(e,'cx') - num(e,'rx'), num(e,'cy') - num(e,'ry'), 2 * num(e,'rx'), 2 * num(e,'ry')];
        return [g.getAttribute('data-node'), box([[x, y], [x + w, y], [x, y + h], [x + w, y + h]].map(p => from(e, ...p)))];
      });
      const edges = [...document.querySelectorAll('.curve, .edge')].map(g => {
        const v = g.querySelector('.line').getAttribute('d').match(/-?[\\d.]+/g).map(Number), pts = [];
        for (let i = 0; i < v.length; i += 2) pts.push(mm(v[i], v[i + 1]));
        return [pts, [...g.querySelectorAll('.tip')].map(t => mm(...t.getAttribute('points').split(' ')[0].split(',').map(Number)))];
      });
      const labels = [...document.querySelectorAll('#world .lbl')].map(g => {
        const t = g.querySelector('text');
        return [from(t.parentNode, num(t, 'x'), num(t, 'y')), [...g.textContent.replace(/\\s/g, '')].length];
      });
      return [nodes, edges, labels];
    }""")
    return raw


def middle(pts):
    if len(pts) == 3:                                  # a right angle: its corner
        return pts[1]
    k = (0.125, 0.375, 0.375, 0.125) if len(pts) == 4 else (0.5, 0.5)
    return sum(c * p[0] for c, p in zip(k, pts)), sum(c * p[1] for c, p in zip(k, pts))


def check_geometry(s):
    worst = {"node outline": 0.0, "edge end": 0.0, "curve middle": 0.0, "arrow tip": 0.0, "label": 0.0}

    def note(kind, a, b, what):
        d = max(math.hypot(p[0] - q[0], p[1] - q[1]) for p, q in zip(a, b))
        worst[kind] = max(worst[kind], d)
        if os.environ.get("GEOMETRY_VERBOSE") and d > 0.03:
            print(f"      {kind} {d:.4f} mm: {what}")
        ok(d < 0.2, f"{kind} is {d:.3f} mm off: {what}")

    with tempfile.TemporaryDirectory() as d:
        for i, scene in enumerate(geometry_scenes()):
            validate(scene)
            t_nodes, t_edges, glyphs = truth(scene, Path(d))
            c_nodes, c_edges, labels = canvas_geometry(s, scene)
            eq([n for n, _ in t_nodes], [n for n, _ in c_nodes], "same nodes drawn")
            round_ones = {n["id"] for n in scene["nodes"] if "rotate" in n and n["shape"] == "ellipse"}
            for (nid, t), (_, c) in zip(t_nodes, c_nodes):
                if nid in round_ones:                 # its box is not that of its control points; the lines that end at it tell
                    continue
                note("node outline", [t[:2], t[2:]], [c[:2], c[2:]], f"scene {i}, node {nid}")
            at = 0
            for (pos, count) in labels:               # where each label's first letter sits
                note("label", [glyphs[at]], [pos], f"scene {i}, glyph {at}")
                at += count
            eq(at, len(glyphs), "every glyph in the PDF accounted for")
            for e, (tl, tt), (cl, ct) in zip(scene.get("curves", []) + scene["edges"], t_edges, c_edges):
                eq((len(tl), len(tt)), (len(cl), len(ct)), f"same path structure: {e}")
                note("edge end", [tl[0], tl[-1]], [cl[0], cl[-1]], f"scene {i}, {e}")
                if "points" in e or "rounded" in e:
                    note("curve middle", tl, cl, f"scene {i}, {e}")       # every point and handle of it
                else:
                    note("curve middle", [middle(tl)], [middle(cl)], f"scene {i}, {e}")
                if tt:                                # order of the two tips may differ
                    note("arrow tip", tt, [min(ct, key=lambda q: math.dist(p, q)) for p in tt], f"scene {i}, {e}")
    return worst


# -------------------------------------------------------------------- main
def main():
    global END
    from tikzscene.model import END
    from playwright.sync_api import sync_playwright
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shots", type=Path, help="write screenshots into this folder")
    ap.add_argument("--no-geometry", action="store_true")
    args = ap.parse_args()
    if args.shots:
        args.shots.mkdir(parents=True, exist_ok=True)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{httpd.server_port}/"
    problems, passed = [], 0

    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=CHROME, args=["--no-sandbox"])

        def open_page(base=url, **kw):
            ctx = browser.new_context(accept_downloads=True, **kw)
            page = ctx.new_page()
            # the 422 of the TeX-error check is logged by the browser itself
            page.on("console", lambda m: problems.append(m.text) if m.type in ("error", "warning") and "422" not in m.text else None)
            page.on("pageerror", lambda e: problems.append(str(e)))
            page.on("dialog", lambda d: (problems.append("dialog: " + d.message), d.dismiss()))
            page.on("request", lambda r: problems.append("outside request: " + r.url) if not r.url.startswith((base, "data:", "blob:", "file:")) else None)
            return page

        checks = [check_draw_and_edit, check_edges, check_code, check_pending_input, check_undo, check_multi, check_widths_ways_loops, check_untrusted,
                  lambda s: check_import(s, args.shots), check_nothing_is_lost, check_preview, check_persistence, check_keyboard, check_tools_and_hints,
                  check_diamond_label_place_and_overlaps, check_points_and_lines, check_curves, check_free_ways_and_turns, lambda s: check_export(s, args.shots), check_tex_files]
        names = ["draw, connect, move, resize", "edges: bend and reconnect", "code panel", "typed but not yet confirmed", "undo and redo", "multi-select, align, inspector", "widths, right angles, loops",
                 "untrusted labels", "import: all outcomes", "nothing is lost", "preview and TeX errors", "autosave and files", "keyboard only", "tool names, rounded, locked tools, hints",
                 "diamond, place of a label, overlaps", "points, lines, two texts", "curves", "free directions, turned nodes, handles", "export as SVG and PNG", "open and download .tex"]
        for name, check in zip(names, checks):
            page = open_page(viewport={"width": 1400, "height": 860})
            page.goto(url)
            page.wait_for_function("() => server.ok")
            try:
                check(Studio(page))
                passed += 1
                print("ok   ", name)
            except Exception as exc:                  # report all, not only the first
                problems.append(f"{name}: {type(exc).__name__}: {exc}")
                print("FAIL ", name)
                if args.shots:
                    page.screenshot(path=str(args.shots / f"fail-{passed}.png"))
            page.context.close()

        page = open_page(viewport={"width": 1400, "height": 860})        # opened as a file: no server at all
        page.goto(HTML.as_uri())
        s = Studio(page)
        s.load(FIXTURE)
        ok("python3 -m tikzscene.server" in page.locator("#foot").inner_text(), "says how to start the server")
        eq(from_tikz(s.code()), FIXTURE, "works from file://")
        page.context.close()
        passed += 1
        print("ok    without a server, from file://")

        static = ThreadingHTTPServer(("127.0.0.1", 0), Static)            # a static host: only files, no TikZ Studio server
        threading.Thread(target=static.serve_forever, daemon=True).start()
        base, pages = f"http://127.0.0.1:{static.server_port}/", "https://hamedkhalilian.github.io/tikz-studio/"
        asked = []

        def host(route):                                                  # the same files under the https address of GitHub Pages
            path = route.request.url[len(pages):]
            asked.append(path)
            file = ROOT / (path or "index.html")
            if file.is_file():
                route.fulfill(status=200, content_type="text/html; charset=utf-8", body=file.read_bytes())
            else:
                route.fulfill(status=404, content_type="text/html", body="<h1>404</h1>")
        for name, at, paths, first in (("static host", base, lambda: list(Static.requests), ["/", "/tikzscene/studio.html"]),
                                       ("https address of GitHub Pages (simulated)", pages, lambda: list(asked), ["", "tikzscene/studio.html"])):
            page = open_page(base=at, viewport={"width": 1400, "height": 860})
            if at == pages:
                page.route(pages + "**", host)
            page.goto(at)
            page.wait_for_url(at + "tikzscene/studio.html")
            page.wait_for_function("() => document.querySelector('#foot').textContent")
            try:
                eq(paths(), first, "the root leads to the editor, and nothing else is requested")
                eq(check_alone(Studio(page), paths), first[1:], "one request for the reload, none to an API")
                passed += 1
                print("ok    without a server,", name)
            except Exception as exc:
                problems.append(f"{name}: {type(exc).__name__}: {exc}")
                print("FAIL ", name)
            page.context.close()
        static.shutdown()

        if args.shots:
            for width in (1280, 390):
                page = open_page(viewport={"width": width, "height": 844})
                page.goto(url)
                page.locator("#examples").select_option("flow")
                page.locator("#export").click()
                ok(page.evaluate("document.documentElement.scrollWidth") <= width, "no sideways scrolling")
                page.screenshot(path=str(args.shots / f"toolbar-{width}.png"))
                page.context.close()
            for name, kw in (("light", {}), ("dark", {"color_scheme": "dark"}), ("phone", {"viewport": {"width": 390, "height": 844}, "has_touch": True, "is_mobile": True})):
                page = open_page(**{"viewport": {"width": 1400, "height": 860}, **kw})
                page.goto(url)
                s = Studio(page)
                for ex in ("flow", "diagram", "cash"):
                    page.locator("#examples").select_option(ex)
                    s.js({"flow": "select(['valid'])", "diagram": "select([], [7])", "cash": "select(['t1','t2','t3'])"}[ex])
                    page.wait_for_timeout(150)
                    ok(page.evaluate("document.documentElement.scrollWidth") <= page.viewport_size["width"], "no sideways scrolling")
                    page.screenshot(path=str(args.shots / f"{name}-{ex}.png"), full_page=name == "phone")
                page.context.close()

        if not args.no_geometry and shutil.which("pdflatex"):
            try:
                import pdfminer  # noqa: F401
            except ImportError:
                print("skip  geometry: pdfminer.six is not installed")
            else:
                page = open_page(viewport={"width": 1400, "height": 860})
                page.goto(url)
                worst = check_geometry(Studio(page))
                passed += 1
                print("ok    geometry against pdflatex, largest deviation:", ", ".join(f"{k} {v:.4f} mm" for k, v in worst.items()))
        browser.close()
    httpd.shutdown()
    for p in problems:
        print("PROBLEM", p)
    print(f"{passed} checks passed, {len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
