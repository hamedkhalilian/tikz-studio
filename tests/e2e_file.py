"""Editing one .tex file in place, in a real browser: python3 tests/e2e_file.py"""
import json
import sys
import tempfile
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from playwright.sync_api import sync_playwright
from tikzscene import from_tikz, to_tikz
from tikzscene.figurefile import FigureFile, find_picture
from tikzscene.server import make_server
from tests.test_figurefile import FOREIGN, MOVED, SCENE

CHROME = "/usr/bin/google-chrome"


def eq(got, want, what):
    if got != want:
        raise AssertionError(f"{what}\n  got:  {got!r}\n  want: {want!r}")
    print("ok   ", what)


def main():
    with tempfile.TemporaryDirectory() as d, sync_playwright() as pw:
        path = Path(d) / "flow.tex"
        frame = "% before\n%s% after\n"
        path.write_text(frame.replace("%s", to_tikz(SCENE)), "utf-8")
        srv = make_server(0, figure=FigureFile(path))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{srv.server_address[1]}/"
        b = pw.chromium.launch(executable_path=CHROME, args=["--no-sandbox"])
        ctx = b.new_context(viewport={"width": 1400, "height": 860})
        p, errors, dialogs = ctx.new_page(), [], []
        p.on("pageerror", lambda e: errors.append(str(e)))
        p.on("dialog", lambda x: (dialogs.append(x.message), x.accept()))
        def disk():
            t = path.read_text("utf-8")
            a, z = find_picture(t)
            return from_tikz(t[a:z])
        def ready():
            p.wait_for_function("() => server.ok && figure")
            p.wait_for_timeout(200)
        def save(key=False):
            p.keyboard.press("Control+s") if key else p.locator("#save").click()
            p.wait_for_function("() => !saving")
            p.wait_for_timeout(100)
        p.goto(url)
        ready()
        eq(p.evaluate("scene"), SCENE, "the file is on the canvas")
        eq((p.locator("#save").inner_text(), p.evaluate("undoStack.length")), ("Saved flow.tex", 0), "nothing to save, nothing to undo")
        for kind in ("svg", "png"):
            p.locator("#export").click()
            with p.expect_download() as dl: p.locator("#" + kind).click()
            eq((dl.value.suggested_filename, p.locator("#save").inner_text()), ("flow." + kind, "Saved flow.tex"), f"{kind.upper()} export: named after the file, which stays as it is")
        # drag node b with the mouse, save with Ctrl+S
        xy = p.evaluate("(()=>{const r=canvas.getBoundingClientRect(),n=nodeById('b');return [r.x+view.x+n.x*PX*view.z,r.y+view.y-n.y*PX*view.z,20*PX*view.z]})()")
        p.mouse.move(xy[0], xy[1]); p.mouse.down(); p.mouse.move(xy[0], xy[1] - xy[2] / 2); p.mouse.move(xy[0], xy[1] - xy[2]); p.mouse.up()
        eq((p.locator("#save").inner_text(), p.title()[0]), ("Save flow.tex", "●"), "unsaved is shown")
        eq(disk(), SCENE, "not written before Save")
        save(key=True)
        eq(path.read_text("utf-8"), frame.replace("%s", to_tikz(MOVED)), "Ctrl+S writes the picture and nothing else")
        # reload with unsaved work
        p.evaluate("commit(s => { s.nodes[1].x = 55; })")
        p.reload(); ready()
        eq((p.evaluate("scene.nodes[1].x"), p.locator("#save").inner_text()), (55, "Save flow.tex"), "unsaved work survives a reload")
        # another program writes; we save: asked, and theirs is kept
        path.write_text(to_tikz(SCENE), "utf-8")
        dialogs.clear()
        save()
        eq((len(dialogs), "changed by another program" in dialogs[0]), (1, True), "asks before replacing another program's version")
        eq((path.with_name("flow.tex.bak").read_text("utf-8"), disk()["nodes"][1]["x"]), (to_tikz(SCENE), 55), "both versions exist")
        # another program writes and we have nothing unsaved: shown on return
        path.write_text(to_tikz(MOVED), "utf-8")
        p.evaluate("lookAtFile()"); p.wait_for_timeout(400)
        eq(p.evaluate("scene"), MOVED, "a change from outside appears when we have nothing unsaved")
        # unsaved here + changed there + reload: file shown, ours by Undo
        p.evaluate("commit(s => { s.nodes[1].x = 70; })")
        path.write_text(to_tikz(SCENE), "utf-8")
        p.reload(); ready()
        eq(p.evaluate("scene"), SCENE, "after a reload the file is shown")
        p.evaluate("undo()")
        eq(p.evaluate("scene.nodes[1].x"), 70, "and Undo brings our version back")
        # a half-typed label is included in Ctrl+S
        p.evaluate("select(['a'])")
        p.locator("#inspector input.code").first.click()
        p.keyboard.press("Control+a"); p.keyboard.type("New")
        save(key=True)
        eq(disk()["nodes"][0]["label"], "New", "Ctrl+S includes a half-typed label")
        # an empty sheet does not wipe the file
        p.locator("#new").click()
        kept = path.read_text("utf-8")
        eq(p.locator("#save").is_disabled(), True, "an empty sheet cannot be saved")
        p.keyboard.press("Control+s"); p.wait_for_timeout(300)
        eq(path.read_text("utf-8"), kept, "nor with Ctrl+S")
        p.close(run_before_unload=False)
        # foreign TikZ: shown as text, importable, never replaced unasked
        path.write_text(FOREIGN.replace("\\draw (0,0) -- (1,1);", "\\node[draw] (a) at (0,0) {A}; \\node[draw] (b) at (2,0) {B}; \\draw[->] (a) -- (b);").replace("[scale=2]", "[>=Stealth]").replace("\\begin{document}", "\\usetikzlibrary{arrows.meta}\n\\begin{document}"), "utf-8")
        foreign = path.read_text("utf-8")
        p = ctx.new_page(); p.on("pageerror", lambda e: errors.append(str(e))); p.on("dialog", lambda x: x.accept())
        p.goto(url); ready()
        eq((p.locator("#code").input_value(), p.locator("#import").is_visible()), (foreign, True), "foreign TikZ is shown with an Import button")
        p.keyboard.press("Control+s"); p.wait_for_timeout(300)
        eq(path.read_text("utf-8"), foreign, "saving before the import changes nothing")
        # drawn without importing: that is unsaved work, and a reload must not lose it
        p.evaluate("commit(s => { s.nodes.push({id: 'q', shape: 'circle', x: 0, y: 0, draw: '#000000'}); })")
        eq(p.locator("#save").inner_text(), "Save flow.tex", "a drawing over text that is not imported counts as unsaved")
        p.reload(); ready()
        eq((p.evaluate("scene.nodes.length"), p.locator("#code").input_value()), (1, foreign), "and survives a reload, with the text")
        p.evaluate("undoStack.length = 0; replaceScene({nodes: [], edges: []}, true)")
        eq(p.locator("#save").inner_text(), "Saved flow.tex", "without it there is nothing to save")
        p.locator("#import").click()
        p.wait_for_function("() => !job", timeout=90000)
        print("      import says:", p.locator("#importmsg").inner_text() or p.locator("#toast").inner_text())
        if p.locator("#review").is_visible(): p.locator("#accept").click()
        eq(p.evaluate("scene.nodes.length"), 2, "imported")
        save()
        t = path.read_text("utf-8")
        eq((len(disk()["nodes"]), "5\\% sure" in t, (path.with_name("flow.tex.bak2")).read_text("utf-8") == foreign), (2, True, True), "saved into the document, original kept")
        eq(errors, [], "no errors on the page")
        if len(sys.argv) > 1: p.screenshot(path=sys.argv[1])
        b.close(); srv.shutdown()


if __name__ == "__main__":
    main()
