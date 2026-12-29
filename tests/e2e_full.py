"""The whole chain with nothing faked: browser -> server -> TeX -> local model.

    python tests/e2e_full.py [--model qwen2.5-coder:3b] [--shots DIR]

Needs playwright, Chrome, pdflatex, pdftoppm and a running Ollama. Not a
unittest: a model on a CPU takes one to a few minutes per picture.
"""
from __future__ import annotations

import argparse
import base64
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tikzscene import from_tikz, to_tikz  # noqa: E402
from tikzscene.llm import OllamaClient  # noqa: E402
from tikzscene.render import render_document, to_png  # noqa: E402
from tikzscene.serialize import to_document  # noqa: E402
from tikzscene.server import make_server  # noqa: E402

CORPUS = ROOT / "tests" / "corpus"
# Written for this test; no prompt was tuned on it.
NEW = r"""\begin{tikzpicture}[>=stealth, box/.style={draw, rounded corners, fill=blue!10, minimum height=8mm}]
  \node[box] (q) at (0,0) {Quotes};
  \node[box, right=1.5cm of q] (b) {Bootstrap};
  \node[box, below=1cm of b, fill=red!15] (r) {Report $\Delta$};
  \draw[->] (q) -- node[above] {daily} (b);
  \draw[->, dashed] (b) -- (r);
\end{tikzpicture}
"""
# No node: nothing that TeX could measure, so the model is asked, and nothing that a scene could hold.
CURVE = r"\begin{tikzpicture}\draw[very thick] (0,0) .. controls (1,3) and (3,-3) .. (4,1);\end{tikzpicture}"
# Two matrices, one with \node cells: TeX cannot tell which text is whose, so the model is asked.
ASK = r"""\usetikzlibrary{matrix}
\begin{tikzpicture}
  \matrix (m) [matrix of nodes, column sep=8mm] {Input & Curve \\ Items & Plans \\};
  \matrix at (0,-3) {\node[draw] {Report}; \\};
\end{tikzpicture}
"""
CASES = [("styles", (CORPUS / "03_styles_colours.tex").read_text("utf-8"), "matched"),
         ("other arrowheads", (CORPUS / "01_absolute.tex").read_text("utf-8"), "approximate"),
         ("a plot", (CORPUS / "09_plot.tex").read_text("utf-8"), "approximate"),
         ("a free curve", CURVE, "render-only"),
         ("matrices", ASK, "matched"),
         ("new figure", NEW, "approximate")]


def main():
    from playwright.sync_api import sync_playwright
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5-coder:3b")
    ap.add_argument("--shots", type=Path)
    a = ap.parse_args()
    server = make_server(0, OllamaClient(model=a.model))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    problems = []

    def check(cond, what):
        print(("    ok    " if cond else "    WRONG ") + what, flush=True)
        if not cond:
            problems.append(what)

    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.environ.get("CHROME", "/usr/bin/google-chrome"))
        p = browser.new_page(viewport={"width": 1400, "height": 860}, device_scale_factor=2)
        p.on("console", lambda m: m.type == "error" and problems.append("console: " + m.text))
        p.on("pageerror", lambda e: problems.append("page error: " + str(e)))
        p.goto(f"http://127.0.0.1:{server.server_address[1]}/")
        for name, src, expected in CASES:
            print(name, flush=True)
            before = p.evaluate("JSON.stringify(scene)")
            p.locator("#tab-code").click()
            p.locator("#code").fill(src)
            p.locator("#import").click()
            started = time.monotonic()
            p.wait_for_function("() => !job || document.querySelector('#review').open", timeout=900_000)
            seconds = time.monotonic() - started
            if a.shots:
                p.screenshot(path=str(a.shots / f"{name.replace(' ', '_')}.png"))
            reviewed = p.locator("#review[open]").count() == 1
            check(reviewed == (expected == "approximate"), f"review dialog: {reviewed} ({seconds:.0f} s)")
            if reviewed:
                print("         " + p.locator("#review-text").inner_text())
                p.locator("#accept").click()
            note = p.locator("#importmsg").inner_text().replace("\n", " ")
            print("         " + note)
            after = p.evaluate("JSON.stringify(scene)")
            check((after == before) == (expected == "render-only"), "canvas changed only by a usable import")
            if expected == "render-only":
                p.locator("#tab-code").click()          # the preview is in front
                p.locator("#importstop").click()
                p.locator("#discard").click()
                continue
            code, scene = p.locator("#code").input_value(), p.evaluate("scene")
            check(to_tikz(scene) == code and from_tikz(code) == scene, "code panel and canvas agree, in Python too")
        print("stop while the model reads", flush=True)
        calls, before = [], p.evaluate("JSON.stringify(scene)")
        complete = server.client.complete
        server.client.complete = lambda *x, **k: (calls.append(1), complete(*x, **k))[1]
        p.locator("#tab-code").click()
        p.locator("#code").fill(CURVE.replace("(4,1)", "(4,2)"))
        p.locator("#import").click()
        while not calls:
            p.wait_for_timeout(50)
        p.wait_for_timeout(1500)
        p.locator("#importstop").click()
        started = time.monotonic()
        while any(t.is_alive() for t in server.jobs._threads):
            p.wait_for_timeout(50)
            if time.monotonic() - started > 60:
                break
        check(time.monotonic() - started < 10, f"the model stops ({time.monotonic() - started:.1f} s)")
        check(p.evaluate("JSON.stringify(scene)") == before, "and the canvas is as it was")
        p.locator("#discard").click()
        print("a label only TeX can set", flush=True)
        p.evaluate("""() => replaceScene({version: 1, edges: [], nodes: [{id: "a", shape: "circle", x: 0, y: 0, draw: "#000000",
            label: "\\\\begin{tabular}{@{}c@{}}Risk\\\\\\\\{\\\\scriptsize limit}\\\\end{tabular}"},
            {id: "b", shape: "rectangle", x: 40, y: 0, draw: "#000000", label: "B"}]})""")
        p.wait_for_selector("#canvas image, svg image", state="attached", timeout=30_000)
        radius = p.evaluate("halfSize(nodeById('a')).hw")
        check(5 < radius < 9, f"it is a picture on the canvas, in TeX's size (radius {radius:.2f} mm)")
        # and now the point of it all: tune the imported figure with the mouse
        scene = p.evaluate("scene")
        node = scene["nodes"][0]
        box = p.locator(f'[data-node="{node["id"]}"]').first.bounding_box()
        x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        p.mouse.move(x, y), p.mouse.down(), p.mouse.move(x - 40, y - 30, steps=8), p.mouse.up()
        moved = p.evaluate("scene")["nodes"][0]
        check((moved["x"], moved["y"]) != (node["x"], node["y"]), "dragging a node of the import moves it")
        check(from_tikz(p.locator("#code").input_value())["nodes"][0] == moved, "and its code follows")
        p.locator("#tab-preview").click()
        p.wait_for_selector("#preview:not([aria-busy]) img", timeout=60_000)      # not the previous one
        shown = p.locator("#preview img").get_attribute("src").split(",", 1)[1]
        wanted = to_png(render_document(to_document(p.evaluate("scene")), 200))
        check(base64.b64decode(shown) == wanted, "the preview is pdflatex's picture of the tuned figure")
        if a.shots:
            p.screenshot(path=str(a.shots / "tuned.png"))
        browser.close()
    server.shutdown()
    print(f"{len(problems)} problems", *problems, sep="\n")
    return bool(problems)


if __name__ == "__main__":
    sys.exit(main())
