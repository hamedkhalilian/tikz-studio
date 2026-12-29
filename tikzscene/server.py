"""The local web server: serves the Studio and its small JSON API.

    python -m tikzscene.server [--port 8765] [--open] [--file figure.tex]

With --file, the Studio opens that file and "Save" writes the picture back into it.
No request can name another file.

It listens on 127.0.0.1 only. That alone does not keep other *web pages* out:
any site open in your browser can send requests to localhost. Hence three
checks on every request, before anything is parsed or compiled:

  Host          must name this server       (stops DNS rebinding)
  Origin        if sent, must be this server (stops cross-site requests)
  Content-Type  must be application/json     (a cross-site form cannot send it)
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import secrets
import threading
import sys
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .figurefile import FigureFile, FileError
from .importer import import_tikz
from .labels import MAX_LABELS, typeset
from .llm import LLMError, OllamaClient
from .model import LABEL_MAX, SceneError
from .oracle import overlay
from .render import RenderError, normalise_source, render_document, to_png
from .serialize import to_document, to_tikz

STUDIO = Path(__file__).with_name("studio.html")
MAX_BODY = 256 * 1024
KEEP_JOBS = 8               # finished imports kept for polling
CSP = ("default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
       "img-src data: blob:; connect-src 'self'; base-uri 'none'; form-action 'none'; "
       "frame-ancestors 'none'")


class ApiError(Exception):
    def __init__(self, status, kind, message, log=None):
        super().__init__(message)
        self.status = status
        self.body = {"error": {"kind": kind, "message": message}}
        if log:
            self.body["error"]["log"] = log


def _render_error(exc):
    status = {"no_tool": 503, "timeout": 422}.get(exc.kind, 422)
    return ApiError(status, exc.kind, str(exc), exc.log)


def _b64(image):
    return base64.b64encode(to_png(image)).decode("ascii")


class Cancelled(Exception):
    pass


class Jobs:
    """One import at a time: a local model already uses every core.

    A cancelled job makes room at once; its thread notices at the next step."""

    def __init__(self):
        self._lock = threading.Lock()
        self._jobs, self._threads = {}, []

    def start(self, work):
        with self._lock:
            if any(j["state"] == "running" for j in self._jobs.values()):
                raise ApiError(429, "busy", "An import is already running, perhaps in another tab.")
            self._threads = [t for t in self._threads if t.is_alive()]
            if len(self._threads) >= 3:
                raise ApiError(429, "busy", "Stopped imports are still winding down; try again in a moment.")
            while len(self._jobs) >= KEEP_JOBS:
                del self._jobs[next(iter(self._jobs))]
            job = secrets.token_urlsafe(12)
            self._jobs[job] = {"state": "running", "progress": "Starting",
                               "started": time.monotonic()}
            thread = threading.Thread(target=self._run, args=(job, work), daemon=True)
            self._threads.append(thread)
            thread.start()
        return job

    def _is_running(self, job):
        return self._jobs.get(job, {}).get("state") == "running"

    def cancel(self, job):
        self.get(job)                            # 404 if there is none
        with self._lock:
            if self._is_running(job):
                self._jobs[job].update(state="cancelled", progress="Stopped")

    def _run(self, job, work):
        def progress(text=None):
            """Report a step; raises Cancelled once nobody waits any more."""
            with self._lock:
                if not self._is_running(job):
                    raise Cancelled
                if text:
                    self._jobs[job]["progress"] = text
        try:
            done = {"state": "done", "progress": "Done", "result": work(progress)}
        except Cancelled:
            return
        except RenderError as exc:
            done = {"state": "failed", "progress": "Failed", **_render_error(exc).body}
        except Exception as exc:                 # a job must never stay "running"
            done = {"state": "failed", "progress": "Failed",
                    "error": {"kind": "internal", "message": f"{type(exc).__name__}: {exc}"}}
        with self._lock:
            if self._is_running(job):
                self._jobs[job].update(done)

    def get(self, job):
        with self._lock:
            if job not in self._jobs:
                raise ApiError(404, "not_found", "No such import.")
            state = dict(self._jobs[job])
        state["elapsed"] = round(time.monotonic() - state.pop("started"), 1)
        return state


class _Reporting:
    """Wraps the model client so the user sees which attempt is running."""

    def __init__(self, client, progress):
        self._client, self._progress, self._n = client, progress, 0

    def _stopped(self):
        try:
            self._progress()
        except Cancelled:
            return True
        return False

    def complete(self, messages, schema):
        self._n += 1
        self._progress(f"The local model is reading the picture (attempt {self._n})")
        try:
            return self._client.complete(messages, schema, stop=self._stopped)
        finally:
            self._progress("Compiling the answer and comparing it with the original")


def run_import(src, client, progress):
    progress("Checking whether this is TikZ Studio code")
    r = import_tikz(src, _Reporting(client, progress))
    out = {"status": r.status, "scene": r.scene, "message": r.message, "remark": r.remark,
           "score": r.diff.score if r.diff else None, "attempts": r.attempts,
           "original_png": None, "candidate_png": None, "overlay_png": None}
    if r.status != "exact":                      # exact needs no judging
        original = render_document(normalise_source(src))
        out["original_png"] = _b64(original)
        if r.scene is not None:
            candidate = render_document(to_document(r.scene))
            out["candidate_png"] = _b64(candidate)
            out["overlay_png"] = _b64(overlay(original, candidate))
    return out


class Handler(BaseHTTPRequestHandler):
    server_version, sys_version = "TikZStudio", ""
    timeout = 30                                 # a stalled client frees its thread

    def do_GET(self):
        self._answer(self._get)

    def do_POST(self):
        self._answer(self._post)

    def _answer(self, route):
        try:
            self._check_caller()
            route()
        except ApiError as exc:
            self._json(exc.status, exc.body)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            self.log_error("%s: %s", type(exc).__name__, exc)
            self._json(500, {"error": {"kind": "internal", "message": type(exc).__name__}})

    def _check_caller(self):
        port = self.server.server_address[1]
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origin = self.headers.get("Origin")
        if self.headers.get("Host") not in hosts:
            raise ApiError(403, "forbidden", "Wrong Host header.")
        if origin is not None and origin not in {f"http://{h}" for h in hosts}:
            raise ApiError(403, "forbidden", "Requests from other sites are refused.")

    # ------------------------------------------------------------- routes
    def _get(self):
        path = self.path.split("?", 1)[0]
        if path == "/":
            self._send(200, "text/html; charset=utf-8", STUDIO.read_bytes())
        elif path == "/api/health":
            self._json(200, self._health())
        elif path == "/api/file":
            self._json(200, self._file(lambda f: f.read()))
        elif path.startswith("/api/import/"):
            self._json(200, self.server.jobs.get(path[len("/api/import/"):]))
        else:
            raise ApiError(404, "not_found", "No such page.")

    def _post(self):
        body = self._body()
        m = re.fullmatch(r"/api/import/([\w-]+)/cancel", self.path)
        if m:
            self.server.jobs.cancel(m.group(1))
            return self._json(200, {})
        if self.path == "/api/render":
            self._json(200, self._render(body))
        elif self.path == "/api/file":
            self._json(200, self._file(lambda f: f.write(
                body.get("scene"), _text(body, "base"), body.get("overwrite") is True)))
        elif self.path == "/api/labels":
            self._json(200, self._labels(body))
        elif self.path == "/api/import":
            src, client = _text(body, "tikz"), self.server.client
            job = self.server.jobs.start(lambda progress: run_import(src, client, progress))
            self._json(200, {"job": job})
        else:
            raise ApiError(404, "not_found", "No such endpoint.")

    def _file(self, work):
        if self.server.figure is None:
            raise ApiError(404, "not_found", "The Studio was started without a file.")
        try:
            with self.server.file_lock:
                return work(self.server.figure)
        except FileError as exc:
            raise ApiError(409 if exc.kind == "changed" else 422, exc.kind, str(exc)) from None
        except SceneError as exc:
            raise ApiError(400, "invalid_scene", str(exc)) from None

    def _health(self):
        ok, message = self.server.client.available()
        problem = _tex_problem()
        return {"tex": problem is None, "raster": problem is None, "tex_message": problem,
                "file": self.server.figure.path.name if self.server.figure else None,
                "llm": {"ok": ok, "model": getattr(self.server.client, "model", ""),
                        "message": message}}

    def _labels(self, body):
        """The texts that the canvas cannot set itself: [[label, colour, background], ...]"""
        items = body.get("labels")
        if not (isinstance(items, list) and 1 <= len(items) <= MAX_LABELS and all(
                isinstance(i, list) and len(i) == 3 and all(isinstance(v, str) for v in i)
                and 0 < len(i[0]) <= LABEL_MAX
                and all(re.fullmatch("#[0-9A-F]{6}", v) for v in i[1:]) for i in items)):
            raise ApiError(400, "invalid", f"labels must be 1 to {MAX_LABELS} triples: text, colour, background.")
        try:
            done = typeset(items)
        except RenderError as exc:
            raise _render_error(exc) from None
        return {"labels": [r and dict(r, png=base64.b64encode(r["png"]).decode("ascii")) for r in done]}

    def _render(self, body):
        dpi = body.get("dpi", 150)
        if not isinstance(dpi, int) or isinstance(dpi, bool) or not 50 <= dpi <= 300:
            raise ApiError(400, "invalid", "dpi must be an integer from 50 to 300.")
        if ("scene" in body) == ("tikz" in body):
            raise ApiError(400, "invalid", "Send either scene or tikz.")
        try:
            if "scene" in body:
                tikz, document = to_tikz(body["scene"]), to_document(body["scene"])
            else:
                tikz = _text(body, "tikz")
                document = normalise_source(tikz)
            image = render_document(document, dpi)
        except SceneError as exc:
            raise ApiError(400, "invalid_scene", str(exc)) from None
        except RenderError as exc:
            raise _render_error(exc) from None
        return {"png": _b64(image), "width": image.width, "height": image.height,
                "tikz": tikz}

    # ------------------------------------------------------------ plumbing
    def _body(self):
        kind = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if kind != "application/json":
            raise ApiError(403, "forbidden", "Content-Type must be application/json.")
        try:
            size = int(self.headers.get("Content-Length", ""))
        except ValueError:
            size = -1
        if size < 0:
            raise ApiError(400, "invalid", "Content-Length is missing or wrong.")
        if size > MAX_BODY:
            self.close_connection = True
            raise ApiError(413, "too_large", f"The limit is {MAX_BODY // 1024} kB.")
        try:
            body = json.loads(self.rfile.read(size).decode("utf-8"))
        except (ValueError, RecursionError):
            raise ApiError(400, "invalid", "The body is not valid JSON.") from None
        if not isinstance(body, dict):
            raise ApiError(400, "invalid", "The body must be a JSON object.")
        return body

    def _json(self, status, body):
        self._send(status, "application/json", json.dumps(body).encode("utf-8"))

    def _send(self, status, kind, data):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Content-Security-Policy", CSP)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt, *args):
        if self.server.verbose:
            super().log_message(fmt, *args)


_TEX_WORKS = []                                  # filled by the first success


def _tex_problem():
    """None if a small picture really compiles: programs that merely exist may
    still lack the standalone or tikz package."""
    if _TEX_WORKS:
        return None
    try:
        render_document(to_document({"version": 1, "edges": [], "nodes": [
            {"id": "a", "shape": "rectangle", "x": 0, "y": 0, "label": "x"}]}))
    except RenderError as exc:
        if "not found" in exc.log + str(exc) and exc.kind == "tex":
            return (f"{exc}. A TeX package is missing; on Ubuntu/WSL: "
                    "sudo apt install texlive-latex-extra texlive-pictures")
        return str(exc)
    _TEX_WORKS.append(True)
    return None


def _text(body, field):
    v = body.get(field)
    if not isinstance(v, str) or not v.strip():
        raise ApiError(400, "invalid", f"{field} must be a non-empty string.")
    return v


def make_server(port=8765, client=None, verbose=False, figure=None):
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    server.jobs, server.verbose = Jobs(), verbose
    server.figure, server.file_lock = figure, threading.Lock()
    server.client = client if client is not None else OllamaClient()
    return server


def _start(args, figure):
    if figure is None or args.port is not None:
        return make_server(8765 if args.port is None else args.port, verbose=args.verbose, figure=figure)
    # The browser keeps unsaved work per port, so a file gets the same port each time.
    first = 20000 + zlib.crc32(str(figure.path).encode("utf-8")) % 10000
    for port in (first, first + 10000, 0):
        try:
            return make_server(port, verbose=args.verbose, figure=figure)
        except OSError:
            if port == 0:
                raise


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m tikzscene.server", description="TikZ Studio")
    ap.add_argument("--port", type=int, default=None, help="default 8765; with --file one per file")
    ap.add_argument("--file", help="the .tex file with one picture to edit (created if missing)")
    ap.add_argument("--exit-with-stdin", action="store_true",
                    help="stop when standard input closes (for a program that starts the Studio)")
    ap.add_argument("--open", action="store_true", help="open the Studio in the browser")
    ap.add_argument("--verbose", action="store_true", help="log every request")
    args = ap.parse_args(argv)
    try:
        figure = FigureFile(args.file) if args.file else None
        server = _start(args, figure)
    except FileError as exc:
        ap.exit(2, f"{exc}\n")
    except LLMError as exc:                      # e.g. a non-local model address
        ap.exit(2, f"{exc}\n")
    except OSError as exc:
        ap.exit(2, f"Cannot listen on port {args.port or 8765}: {exc}. Try --port 8766.\n")
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"TikZ Studio: {url}   (stop with Ctrl+C)", flush=True)
    if args.exit_with_stdin:
        def wait():
            while sys.stdin.buffer.read(1024):
                pass
            server.shutdown()
        threading.Thread(target=wait, daemon=True).start()
    if args.open:
        import webbrowser
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
