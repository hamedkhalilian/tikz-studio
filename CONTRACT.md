# Interface contract (steps 3–8)

Fixed before the parts were built, so that they can be built and tested apart.
Python ≥ 3.8, **standard library only** at run time (no FastAPI, no numpy, no
Pillow, no `requests`). External programs: `pdflatex`, `pdftoppm` (poppler),
and optionally a local Ollama. Existing modules `model.py`, `serialize.py`,
`parse.py`, `scene.schema.json` are frozen: report a bug in them, don't edit.

## tikzscene/render.py  — step 3 and the sandbox of step 8

```python
class RenderError(Exception):      # .kind in {"tex","timeout","too_large","forbidden","no_tool"}, .log: str
def compile_tex(document: str, timeout: float = 20.0) -> bytes          # PDF bytes
def rasterize(pdf: bytes, dpi: int = 100, timeout: float = 20.0) -> "Image"   # page 1, RGB
def render_document(document: str, dpi: int = 100) -> "Image"
def to_png(image: "Image") -> bytes                                     # zlib-based encoder
def normalise_source(src: str) -> str   # bare tikzpicture | full document -> compilable standalone document
class Image:  # immutable: .width, .height, .data (bytes, RGB, row-major)
```

Environment: `TIKZ_PDFLATEX`, `TIKZ_PDFTOPPM`, `TIKZ_WORKDIR` (as in README).
The TeX input is untrusted: no shell escape, no reading files outside the
temporary directory and the TeX tree, no writing outside it, wall-clock
timeout that kills the whole process group, bounded output size. An LRU cache
keyed by sha256(document, dpi).

## tikzscene/oracle.py  — step 4

```python
@dataclass(frozen=True)
class Diff:
    verdict: str        # "matched" | "approximate" | "different"
    score: float        # 0 = identical … 1 = nothing in common
    detail: dict        # numbers behind the verdict
    hint: str           # one or two plain sentences for a re-prompt, e.g. where ink is missing/extra
def compare(original: Image, candidate: Image) -> Diff
def overlay(original: Image, candidate: Image) -> Image   # visual diff for humans
```

A *sound* judge matters more than a generous one: "matched" must never be
given to a picture with a missing edge, a changed label or a reversed arrow.
Rounding positions to whole millimetres must still come out as "matched".

## tikzscene/llm.py  — step 5

```python
class LLMError(Exception)
class LLMClient(Protocol):
    def complete(self, messages: list[dict], schema: dict, stop=...) -> str  # stop() -> True: give up.      # returns JSON text
class OllamaClient:  # POST {base}/api/chat, stream=False, format=<schema>, temperature 0
    def __init__(self, model=None, base=None, num_thread=None, timeout=600.0)
    # env: TIKZ_LLM_MODEL (default "qwen2.5-coder:7b"), TIKZ_LLM_BASE (default "http://127.0.0.1:11434")
    def available(self) -> tuple[bool, str]
```

`base` must be a loopback address unless `TIKZ_LLM_ALLOW_REMOTE=1`: "nothing
leaves the machine" is enforced in code, not only promised.

## tikzscene/importer.py  — step 6

```python
@dataclass(frozen=True)
class ImportResult:
    status: str               # "exact" | "matched" | "approximate" | "render-only"
    scene: dict | None        # None iff render-only
    diff: Diff | None
    attempts: list[dict]      # one per LLM call, empty without one: {"problems": [...], "score": float|None, "verdict": str|None}
    message: str              # plain English for the user
def import_tikz(src: str, client: LLMClient | None, max_attempts: int = 3,
                render=render_document, compare=compare) -> ImportResult
```

1. `from_tikz(src)` succeeds → "exact", no LLM.
2. The original does not compile → raise RenderError (the user must fix the source).
3. Otherwise TeX compiles the original with hooks (`probe_document`) and gives a `Draft`: the scene, and
   `texts`, the label texts that TeX could tell. If they fill every label, the LLM is never asked, and
   `client=None` is enough. A text that does not compile in our document is dropped and counts as unknown.
4. The LLM is asked for the unknown texts only (or for the whole scene if TeX could not measure it):
   JSON → repair of purely mechanical slips → `validate` → serialize → render → compare.
   Invalid or "different" → re-prompt with the concrete problems/hint, at most `max_attempts` in all.
5. "matched" is returned at once; it needs a measured draft without notes. Otherwise the best
   "approximate". A *measured* scene that compares as "different" (score < 0.9) is also returned as
   "approximate", with a message that begins "Only partly imported". Otherwise "render-only".

## tikzscene/server.py  — HTTP, 127.0.0.1 only

`python -m tikzscene.server [--port 8765]`, `ThreadingHTTPServer`. JSON in and out. Errors: `{"error": {"kind": str, "message": str, "log": str?}}`.

| Method, path | Request | 200 response |
|---|---|---|
| GET `/` | | `studio.html` |
| GET `/api/health` | | `{"tex": bool, "raster": bool, "tex_message": str\|null, "llm": {"ok": bool, "model": str, "message": str}}` |
| POST `/api/render` | `{"scene": Scene}` or `{"tikz": str}`, opt. `"dpi"` 50–300 | `{"png": base64, "width": int, "height": int, "tikz": str}` |
| POST `/api/labels` | `{"labels": [[text, "#RRGGBB", "#RRGGBB"], ...]}` (1-24; colour, background) | `{"labels": [{"w","h","d","x","y","pw","ph" (pt), "png"} or null, ...]}` |
| GET `/api/file` | only with `--file` | `{"name", "path", "base": sha256, "text", "scene": Scene\|null}`; scene is null for foreign TikZ |
| POST `/api/file` | `{"scene", "base", opt. "overwrite": bool}` | `{"base", "backup": str\|null}`; 409 `changed` if the file is no longer the one with that base |
| POST `/api/import` | `{"tikz": str}` | `{"job": str}` |
| POST `/api/import/<job>/cancel` | `{}` | `{}`; makes room for the next import at once |
| GET `/api/import/<job>` | | `{"state": "running"\|"done"\|"failed"\|"cancelled", "progress": str, "result"?: {"status","scene","message","score","attempts","original_png","candidate_png","overlay_png"}, "error"?: {...}}` |

400 invalid input, 404, 413 body > 256 kB, 422 TeX error, 403 wrong Host/Origin, 429 an import is already running.

## tikzscene/studio.html  — step 7

One self-contained file, no external requests. Its only state is a Scene
(same JSON as `scene.schema.json`): mm with at most two decimals, y up. 1 cm = 40 px at zoom 1.
Works without the server (draw, edit, export); render and import buttons
light up when `/api/health` answers. It carries JavaScript ports of
`validate`, `to_tikz` and `from_tikz` between the markers
`/* BEGIN CORE */` and `/* END CORE */`; the block must run unmodified in Node
and is tested against the Python originals on random scenes.
