"""The HTTP layer, over a real socket. The model is scripted; TeX is real."""
import base64
import http.client
import json
import shutil
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from tikzscene import server, to_tikz
from tikzscene.render import RenderError
from tikzscene.server import MAX_BODY, make_server

FIX = Path(__file__).parent / "fixtures"
FOREIGN = ("\\begin{tikzpicture}\n\\node[draw] (a) at (0,0) {A};\n"
           "\\node[draw,right=2cm of a] (b) {B};\n\\draw[->] (a) -- (b);\n\\end{tikzpicture}")


class Scripted:
    model = "scripted"

    def __init__(self):
        self.answer, self.gate = "{}", threading.Event()
        self.gate.set()

    def available(self):
        return True, "ready"

    def complete(self, messages, schema, **kwargs):
        self.gate.wait(20)
        return self.answer


class ServerCase(unittest.TestCase):
    def setUp(self):
        self.client = Scripted()
        self.server = make_server(0, client=self.client)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.addCleanup(self.client.gate.set)

    def call(self, method, path, body=None, headers=None, raw=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        self.addCleanup(c.close)
        h = {"Content-Type": "application/json"} if method == "POST" else {}
        h.update(headers or {})
        c.request(method, path, raw if raw is not None else
                  (json.dumps(body) if body is not None else None), h)
        r = c.getresponse()
        data = r.read()
        return r.status, (json.loads(data) if "json" in r.getheader("Content-Type") else data)

    def wait_job(self, job):
        for _ in range(600):
            s, state = self.call("GET", f"/api/import/{job}")
            self.assertEqual(s, 200)
            if state["state"] != "running":
                return state
            time.sleep(0.05)
        self.fail("import never finished")


class Guards(ServerCase):
    def test_other_hosts_and_origins_are_refused(self):
        for h in ({"Host": "evil.example"}, {"Origin": "https://evil.example"},
                  {"Origin": "null"}, {"Origin": "http://127.0.0.1:1"}):
            with self.subTest(h):
                self.assertEqual(self.call("GET", "/api/health", headers=h)[0], 403)

    def test_own_origin_is_accepted(self):
        for name in ("127.0.0.1", "localhost"):
            h = {"Host": f"{name}:{self.port}", "Origin": f"http://{name}:{self.port}"}
            self.assertEqual(self.call("GET", "/api/health", headers=h)[0], 200)

    def test_a_cross_site_form_cannot_post(self):
        for kind in ("text/plain", "application/x-www-form-urlencoded"):
            s, _ = self.call("POST", "/api/render", raw='{"tikz":"x"}',
                             headers={"Content-Type": kind})
            self.assertEqual(s, 403)

    def test_bad_bodies(self):
        for raw in ("", "{", "[]", "null", '{"tikz": 3}', '{"tikz": " "}', "{}",
                    '{"tikz":"x","scene":{}}', '{"tikz":"x","dpi":9999}',
                    '{"tikz":"x","dpi":true}', "[" * 100000):
            with self.subTest(raw[:20]):
                self.assertEqual(self.call("POST", "/api/render", raw=raw)[0], 400)

    def test_too_large(self):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        self.addCleanup(c.close)
        c.putrequest("POST", "/api/render")
        c.putheader("Content-Type", "application/json")
        c.putheader("Content-Length", str(MAX_BODY + 1))
        c.endheaders()
        self.assertEqual(c.getresponse().status, 413)

    def test_unknown_paths(self):
        self.assertEqual(self.call("GET", "/../model.py")[0], 404)
        self.assertEqual(self.call("GET", "/api/import/nope")[0], 404)
        self.assertEqual(self.call("POST", "/api/nope", {})[0], 404)

    def test_studio_is_served(self):
        s, page = self.call("GET", "/")
        self.assertEqual(s, 200)
        self.assertIn(b"/* BEGIN CORE */", page)


@unittest.skipUnless(shutil.which("pdflatex") and shutil.which("pdftoppm"), "needs TeX")
class WithTeX(ServerCase):
    scene = json.loads((FIX / "flowchart.json").read_text(encoding="utf-8"))

    def test_render_scene_and_tikz_agree(self):
        s1, a = self.call("POST", "/api/render", {"scene": self.scene})
        s2, b = self.call("POST", "/api/render", {"tikz": to_tikz(self.scene)})
        self.assertEqual((s1, s2), (200, 200))
        self.assertTrue(base64.b64decode(a["png"]).startswith(b"\x89PNG"))
        self.assertEqual((a["width"], a["height"]), (b["width"], b["height"]))
        self.assertEqual(a["tikz"], to_tikz(self.scene))

    def test_invalid_scene_and_tex_error(self):
        s, r = self.call("POST", "/api/render", {"scene": {"version": 1}})
        self.assertEqual((s, r["error"]["kind"]), (400, "invalid_scene"))
        s, r = self.call("POST", "/api/render",
                         {"tikz": "\\begin{tikzpicture}\\nonsense\\end{tikzpicture}"})
        self.assertEqual((s, r["error"]["kind"]), (422, "tex"))
        self.assertIn("nonsense", r["error"]["log"])

    def test_exact_import(self):
        _, r = self.call("POST", "/api/import", {"tikz": to_tikz(self.scene)})
        done = self.wait_job(r["job"])["result"]
        self.assertEqual((done["status"], done["scene"]), ("exact", self.scene))

    def test_wrong_model_answer_never_reaches_the_canvas(self):
        self.client.answer = json.dumps({"version": 1, "edges": [], "nodes": [
            {"id": "z", "shape": "circle", "x": 0, "y": 0, "draw": "#000000", "label": "Z"}]})
        _, r = self.call("POST", "/api/import", {"tikz": FOREIGN})
        done = self.wait_job(r["job"])["result"]
        self.assertNotIn("Z", [n.get("label") for n in done["scene"]["nodes"]])
        self.assertIsNotNone(done["original_png"])

    def test_labels(self):
        status, r = self.call("POST", "/api/labels", {"labels": [
            [r"\bfseries a", "#000000", "#FFFFFF"], [r"\nosuchmacro", "#000000", "#FFFFFF"]]})
        self.assertEqual((status, r["labels"][1]), (200, None))
        self.assertTrue(r["labels"][0]["w"] > 0 and r["labels"][0]["png"])
        for bad in ([], "x", [["a", "black", "#FFFFFF"]], [["a", "#000000"]], [["", "#000000", "#FFFFFF"]],
                    [["a", "#000000}\\input{x}", "#FFFFFF"]], [["a", "#000000", "#FFFFFF"]] * 25):
            self.assertEqual(self.call("POST", "/api/labels", {"labels": bad})[0], 400)

    def test_source_that_does_not_compile_fails_cleanly(self):
        _, r = self.call("POST", "/api/import",
                         {"tikz": "\\begin{tikzpicture}\\nonsense\\end{tikzpicture}"})
        done = self.wait_job(r["job"])
        self.assertEqual((done["state"], done["error"]["kind"]), ("failed", "tex"))

    def test_only_one_import_at_a_time(self):
        self.client.gate.clear()
        _, r = self.call("POST", "/api/import", {"tikz": FOREIGN})
        self.assertEqual(self.call("POST", "/api/import", {"tikz": FOREIGN})[0], 429)
        self.client.gate.set()
        self.wait_job(r["job"])
        self.assertEqual(self.call("POST", "/api/import", {"tikz": FOREIGN})[0], 200)

    def test_a_stopped_import_makes_room(self):
        self.client.gate.clear()
        _, r = self.call("POST", "/api/import", {"tikz": FOREIGN})
        self.assertEqual(self.call("POST", f"/api/import/{r['job']}/cancel", {})[0], 200)
        self.assertEqual(self.wait_job(r["job"])["state"], "cancelled")
        s, r2 = self.call("POST", "/api/import", {"tikz": to_tikz(self.scene)})
        self.assertEqual(s, 200)
        self.assertEqual(self.wait_job(r2["job"])["result"]["status"], "exact")
        self.client.gate.set()
        time.sleep(0.5)                          # the old thread must not revive its job
        self.assertEqual(self.wait_job(r["job"])["state"], "cancelled")
        self.assertEqual(self.call("POST", "/api/import/nope/cancel", {})[0], 404)

    def test_health_compiles_something(self):
        with mock.patch.object(server, "_TEX_WORKS", []), mock.patch.object(
                server, "render_document",
                side_effect=RenderError("tex", "LaTeX Error: File `standalone.cls' not found")):
            h = self.call("GET", "/api/health")[1]
        self.assertFalse(h["tex"])
        self.assertIn("apt install", h["tex_message"])
        self.assertTrue(self.call("GET", "/api/health")[1]["tex"])


if __name__ == "__main__":
    unittest.main()
