"""TeX -> pixels, treating the TeX source as hostile. Standard library only.

    normalise_source : str -> str      any reasonable paste -> one-picture document
    compile_tex      : str -> bytes    sandboxed pdflatex
    rasterize        : bytes -> Image  sandboxed pdftoppm, page 1

What contains the TeX run, outermost first (POSIX programs):

 1. Landlock (Linux >= 5.13): the kernel lets the process read only the system
    directories, the TeX trees and its own temporary directory, and write only
    the latter. This layer is needed: openin_any=p does NOT cover
    \\pdfobj file{/etc/passwd}, \\pdfmapfile{/etc/passwd} or \\openin of
    ~/file and $HOME/file, all of which pdfTeX 1.40.25 opens happily (found by
    trying, see tests/test_render.py).
 2. The -recorder list: if TeX opened anything outside the TeX trees and its
    own directory, the result is thrown away. Portable, but after the fact,
    and TeX can in principle tamper with the list.
 3. -no-shell-escape, openin_any=p, openout_any=p, a whitelisted environment.
 4. rlimits (memory, CPU, size of each file), a watch on the directory's
    total size, and a wall-clock timeout that kills the process group.

A Windows pdflatex.exe started from WSL (TIKZ_PDFLATEX) gets much less.
Layers 1, 2 and the rlimits do not reach a Windows process; environment
variables cross only via WSLENV, and MiKTeX has its own settings instead of
openin_any/openout_any (`initexmf --show-config-values`, AllowUnsafe...Files);
killing the process group kills the WSL-side stub, and Windows may let the .exe
run on. What remains: no shell escape, the timeout for the caller, and the
size watch. Do not feed such a setup files from strangers.
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import zlib
from collections import OrderedDict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

MB = 1 << 20
MAX_MEMORY = 1024 * MB      # address space of one child process
MAX_FILE = 32 * MB          # any one file TeX writes, the PDF included; all together: twice that
MAX_PIXELS = 27_000_000     # the largest valid scene (1.3 m x 1.3 m) at 100 dpi
CACHE_ITEMS, CACHE_BYTES = 64, 256 * MB
LOG_CHARS = 4000


class RenderError(Exception):
    """.kind in {"tex", "timeout", "too_large", "forbidden", "no_tool"}; .log is TeX's."""

    def __init__(self, kind: str, message: str, log: str = ""):
        super().__init__(message)
        self.kind, self.log = kind, log


@dataclass(frozen=True)
class Image:
    """RGB, 8 bits per channel, row-major, no padding."""
    width: int
    height: int
    data: bytes = field(repr=False)

    def __post_init__(self):
        if len(self.data) != 3 * self.width * self.height:
            raise ValueError("data must hold exactly 3 * width * height bytes")


# --------------------------------------------------------------- child process
# Limits are set by a small launcher that then exec's the real program, not by
# preexec_fn: the server is multi-threaded, and Python code between fork and
# exec can deadlock on a lock that another thread held at the time of the fork.
_LAUNCHER = r"""
import ctypes, os, resource, signal, struct, sys
box, mem, size, cpu, n = sys.argv[1], *map(int, sys.argv[2:6])
readable, cmd = sys.argv[6:6 + n], sys.argv[6 + n:]
if n:
    # Landlock has no libc wrapper; the syscall numbers are the same everywhere.
    libc = ctypes.CDLL(None)
    call = libc.syscall
    call.restype = ctypes.c_long
    abi = call(444, None, ctypes.c_size_t(0), 1)
    if abi > 0:
        READ, FILE = 1 | 4 | 8, 1 | 2 | 4
        EVERY = (1 << 13) - 1
        if abi >= 3:
            EVERY |= 1 << 14; FILE |= 1 << 14            # truncate(2)
        attr = struct.pack("Q", EVERY)
        rules = call(444, attr, ctypes.c_size_t(len(attr)), 0)
        for path, rights in [(p, READ) for p in readable] + [
                (box, EVERY & ~1), ("/dev/null", FILE)]:      # ~1: not execute
            try:
                fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
            except OSError:
                continue
            if not os.path.isdir(path):
                rights &= FILE
            if call(445, rules, 1, struct.pack("=Qi", rights, fd), 0):
                sys.exit("sandbox: cannot allow " + path)
            os.close(fd)
        if libc.prctl(38, 1, 0, 0, 0) or call(446, rules, 0):    # 38: no new privileges
            sys.exit("sandbox: cannot enforce")
for what, limit in ((resource.RLIMIT_AS, mem), (resource.RLIMIT_FSIZE, size),
                    (resource.RLIMIT_CPU, cpu), (resource.RLIMIT_CORE, 0)):
    try:
        resource.setrlimit(what, (limit, limit))
    except (ValueError, OSError):
        pass                    # a lower limit is already in force
for s in (signal.SIGPIPE, signal.SIGXFSZ):      # Python ignores these, and
    signal.signal(s, signal.SIG_DFL)            # exec would pass that on
os.execvp(cmd[0], cmd)
"""
_SYSTEM = ("/usr", "/lib", "/lib32", "/lib64", "/bin", "/sbin", "/nix/store",
           "/etc/ld.so.cache", "/etc/texmf", "/etc/fonts", "/var/lib/texmf",
           "/var/cache/fontconfig")
_ENV = re.compile(r"PATH|HOME|LANG|LC_.*|TZ|TEXMF(HOME|VAR|CONFIG|LOCAL|CNF)|"
                  r"LD_LIBRARY_PATH|SANDBOX_TEX_BOX")


def _is_windows_exe(tool: str) -> bool:
    return os.name == "nt" or tool.lower().endswith(".exe")


def _tool(variable: str, default: str) -> str:
    name = os.environ.get(variable) or default
    path = shutil.which(name)
    if not path:
        raise RenderError("no_tool", f"{name} was not found; install it or set {variable}")
    return path


def _environment(tool: str, box: str) -> dict:
    if _is_windows_exe(tool):
        return dict(os.environ)             # Windows programs need far too many
    env = {k: v for k, v in os.environ.items() if _ENV.fullmatch(k)}
    env.update(openin_any="p", openout_any="p", shell_escape="f",
               max_print_line="1000",       # do not break paths in the log
               # Missing fonts: never let TeX's helpers write to the user's
               # tree. Bitmap fonts (T1 without cm-super) may be made, in here.
               MKTEXTFM="0", MKTEXMF="0", MKTEXTEX="0",
               VARTEXFONTS=box, TMPDIR=box)
    return env


@lru_cache(maxsize=8)
def _tex_roots(pdflatex: str) -> tuple:
    """The TeX trees of this installation, as TeX itself reports them."""
    roots = ["/usr/share/texlive", "/usr/share/texmf", "/var/lib/texmf", "/etc/texmf"]
    beside = os.path.join(os.path.dirname(os.path.realpath(pdflatex)), "kpsewhich")
    kpsewhich = beside if os.path.exists(beside) else shutil.which("kpsewhich")
    if kpsewhich:
        try:
            out = subprocess.run(
                [kpsewhich, "-expand-braces", "$TEXMF:$TEXMFROOT:$SELFAUTOLOC"],
                stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=20).stdout
            roots += [p.lstrip("!") for p in out.strip().split(":")]
        except (OSError, subprocess.TimeoutExpired):
            pass
    too_much = {"/", os.path.realpath(os.path.expanduser("~"))}
    return tuple(dict.fromkeys(
        os.path.normpath(p) for p in roots
        if os.path.isabs(p) and os.path.realpath(p) not in too_much))


def _disk_use(box: str) -> int:
    total = 0
    for folder, _, files in os.walk(box):
        for name in files:
            try:
                total += os.lstat(os.path.join(folder, name)).st_size
            except OSError:
                pass                        # deleted meanwhile
    return total


def _kill(process) -> None:
    try:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
    except (ProcessLookupError, PermissionError):
        pass
    process.wait()


def _run(cmd: list, box: str, timeout: float, roots: tuple = (),
         confine: bool = True, max_file: int = MAX_FILE) -> tuple:
    """Run a tool inside directory `box`; return (exit code, its output)."""
    tool = cmd[0]
    if not _is_windows_exe(tool):
        readable = [p for p in dict.fromkeys(_SYSTEM + roots)
                    if confine and sys.platform == "linux" and os.path.exists(p)]
        cmd = [sys.executable, "-I", "-S", "-c", _LAUNCHER,
               box, str(MAX_MEMORY), str(max_file), str(int(timeout) + 2),
               str(len(readable)), *readable, *cmd]
    # Output goes to a file: a pipe would need a reader and an own limit,
    # whereas RLIMIT_FSIZE covers the file.
    with tempfile.TemporaryFile() as out:
        try:
            process = subprocess.Popen(
                cmd, cwd=box, env=_environment(tool, box), stdin=subprocess.DEVNULL,
                stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        except OSError as e:
            raise RenderError("no_tool", f"cannot start {tool}: {e}") from None
        deadline = time.monotonic() + timeout
        try:
            while True:
                try:
                    code = process.wait(0.1)
                    break
                except subprocess.TimeoutExpired:
                    pass
                if time.monotonic() > deadline:
                    raise RenderError("timeout", f"stopped after {timeout:g} s", _tail(out))
                if _disk_use(box) + os.fstat(out.fileno()).st_size > 2 * max_file:
                    raise RenderError("too_large", "the document writes too much output", _tail(out))
        finally:
            if process.returncode is None:
                _kill(process)
        text = _tail(out)
    if code == -getattr(signal, "SIGXFSZ", 0):
        raise RenderError("too_large", "the document writes too much output", text)
    if code == -getattr(signal, "SIGXCPU", 0):
        raise RenderError("timeout", "stopped: too much computing time", text)
    return code, text


def _tail(f, size: int = 200_000) -> str:
    f.seek(0, os.SEEK_END)
    f.seek(max(0, f.tell() - size))
    return f.read().decode("utf-8", "replace")


class _Box:
    """A private temporary directory. Unlike TemporaryDirectory (before 3.10)
    it forgives a leftover that cannot be deleted: on /mnt/c a Windows process
    may still hold its log open."""

    def __enter__(self) -> str:
        self.path = os.path.realpath(tempfile.mkdtemp(
            prefix="tikz-", dir=os.environ.get("TIKZ_WORKDIR") or None))
        return self.path

    def __exit__(self, *_):
        shutil.rmtree(self.path, ignore_errors=True)


# ------------------------------------------------------------------------- TeX
def compile_tex(document: str, timeout: float = 20.0) -> bytes:
    """The PDF of a complete LaTeX document (see normalise_source)."""
    tool = _tool("TIKZ_PDFLATEX", "pdflatex")
    confine = _confinable(tool, *_TEX_PROBE)
    with _Box() as box:
        Path(box, "fig.tex").write_bytes(document.encode("utf-8", "replace"))
        code, out = _run([tool, "-interaction=nonstopmode", "-halt-on-error",
                          "-no-shell-escape", "-recorder", "fig.tex"],
                         box, timeout, _tex_roots(tool), confine)
        if not _is_windows_exe(tool):
            _check_recorder(box, _tex_roots(tool), out)
        if code:
            raise _tex_error(code, out)
        try:
            pdf = Path(box, "fig.pdf").read_bytes()
        except FileNotFoundError:
            raise RenderError("tex", "the document produced no page", out[-LOG_CHARS:]) from None
        return pdf


_TEX_PROBE = ("fig.tex", b"\\documentclass{article}\\begin{document}x\\end{document}",
              "-interaction=nonstopmode")
_PDF_PROBE = ("fig.pdf", b"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
              b"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
              b"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 9 9]>>endobj\n"
              b"trailer<</Root 1 0 R>>\n")


@lru_cache(maxsize=8)
def _confinable(tool: str, name: str, probe: bytes, *arguments: str) -> bool:
    """Does this program work under Landlock at all? One that brings its own
    namespace sandbox (snap, a wrapper) cannot be nested; it then runs with
    the other layers only. Decided with our own file, once per process, so
    that a hostile one has no say in it."""
    if _is_windows_exe(tool):
        return False
    with _Box() as box:
        Path(box, name).write_bytes(probe)
        try:
            return _run([tool, *arguments, name], box, 60, _tex_roots(tool))[0] == 0
        except RenderError:
            return False


def _check_recorder(box: str, roots: tuple, out: str) -> None:
    try:
        lines = Path(box, "fig.fls").read_text("utf-8", "replace").splitlines()
    except OSError:
        return                              # TeX never started; its exit code tells
    ours = tuple(r + "/" for r in roots + (box,))
    here = lines[0][4:] if lines and lines[0].startswith("PWD ") else box
    for line in lines[1:]:
        verb, _, name = line.partition(" ")
        path = os.path.normpath(os.path.join(here, name))
        if verb not in ("INPUT", "OUTPUT") or not path.startswith(ours + (here + "/",)):
            raise RenderError("forbidden", "the document opens a file outside its own folder: "
                              + (name[:200] or "unknown"), out[-LOG_CHARS:])


def _tex_error(code: int, out: str) -> RenderError:
    start = re.search(r"^!", out, re.M)
    log = (out[start.start():][:LOG_CHARS] if start else out[-LOG_CHARS:]).strip()
    # A refusal alone proves nothing: standalone.cls probes /dev/null on every
    # run and is refused. It counts if it is what the error is about, or if TeX
    # died of it without an error message of its own (Landlock).
    for name in re.findall(r"Not (?:reading from|writing to) (.*?) \(open(?:in|out)_any", out) if start \
            else re.findall(r": (/.*?): Permission denied", out):
        if not start or name in log:
            return RenderError("forbidden", "the document opens a file outside its own folder: "
                               + name[:200], log)
    if code < 0 or re.search(r"memory exhausted|out of memory|(?:m|re)alloc", out):
        return RenderError("too_large", "TeX ran out of its memory limit or crashed", log)
    first = log.splitlines()[0].strip("! .") if start else "pdflatex failed"
    line = re.search(r"^l\.(\d+)", log, re.M)
    return RenderError("tex", first + (f" (line {line.group(1)})" if line else ""), log)


# ---------------------------------------------------------------------- pixels
def rasterize(pdf: bytes, dpi: int = 100, timeout: float = 20.0) -> Image:
    """Page 1 as an Image."""
    if not 10 <= dpi <= 1200:
        raise ValueError("dpi must be in 10..1200")
    tool = _tool("TIKZ_PDFTOPPM", "pdftoppm")
    with _Box() as box:
        Path(box, "fig.pdf").write_bytes(pdf)
        # The page size is whatever the document claims (up to kilometres), and
        # hides in compressed objects. So measure it the way it will be used:
        # at 1 dot per inch. The limits of _run hold for this step too.
        small = _pdftoppm(tool, box, 1, timeout)
        w, h = (dpi * max(1, side - 1) for side in small[:2])   # it rounds up
        if w * h > MAX_PIXELS:
            raise RenderError("too_large", f"the picture is about {small[0]} x {small[1]} inches;"
                              f" at {dpi} dpi that is too many pixels")
        w, h, data = _pdftoppm(tool, box, dpi, timeout)
        return Image(w, h, data)


def _pdftoppm(tool: str, box: str, dpi: int, timeout: float) -> tuple:
    page = Path(box, f"page{dpi}.ppm")
    code, out = _run([tool, "-r", str(dpi), "-f", "1", "-l", "1", "-singlefile",
                      "fig.pdf", page.stem], box, timeout,
                     confine=_confinable(tool, *_PDF_PROBE), max_file=4 * MAX_PIXELS)
    try:
        return _read_ppm(page.read_bytes())
    except (OSError, ValueError):
        kind = "too_large" if code < 0 or "emory" in out or "too large" in out.lower() else "tex"
        raise RenderError(kind, "the PDF cannot be turned into pixels", out[-LOG_CHARS:]) from None


def _read_ppm(raw: bytes) -> tuple:
    m = re.match(rb"P6\s+(\d+)\s+(\d+)\s+255\s", raw)
    if not m:
        raise ValueError("not a binary 8-bit PPM file")
    w, h = int(m.group(1)), int(m.group(2))
    data = raw[m.end():]
    if len(data) != 3 * w * h:
        raise ValueError("truncated PPM file")
    return w, h, data


def to_png(image: Image) -> bytes:
    def chunk(tag, body):
        return (struct.pack(">I", len(body)) + tag + body
                + struct.pack(">I", zlib.crc32(tag + body)))
    stride = 3 * image.width
    rows = b"".join(b"\0" + image.data[y:y + stride]        # filter 0: none
                    for y in range(0, stride * image.height, stride))
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", image.width, image.height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows, 6)) + chunk(b"IEND", b""))


# ----------------------------------------------------------------------- cache
_cache = OrderedDict()
_lock = threading.Lock()


def render_document(document: str, dpi: int = 100) -> Image:
    key = (hashlib.sha256(document.encode("utf-8", "replace")).digest(), dpi)
    with _lock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key]
    image = rasterize(compile_tex(document), dpi)       # outside the lock: slow
    with _lock:
        _cache[key] = image
        while len(_cache) > CACHE_ITEMS or (
                len(_cache) > 1 and sum(len(i.data) for i in _cache.values()) > CACHE_BYTES):
            _cache.popitem(last=False)
    return image


# --------------------------------------------------------------------- sources
LIBRARIES = (
    "angles,arrows,arrows.meta,automata,backgrounds,calc,chains,"
    "decorations.markings,decorations.pathmorphing,decorations.pathreplacing,"
    "decorations.text,fit,intersections,matrix,mindmap,patterns,positioning,quotes,"
    "shadows,shapes,shapes.arrows,shapes.callouts,shapes.geometric,shapes.misc,"
    "shapes.multipart,shapes.symbols,trees")
_CLASS = re.compile(r"\\documentclass\s*(?:\[([^\]]*)\])?\s*\{\s*([^}\s]*)\s*\}")
_BEGIN_DOC = re.compile(r"\\begin\s*\{document\}")
_PICTURE = re.compile(r"\\(begin|end)\s*\{tikzpicture\}")
# What may stand before a bare picture and matter to it. Everything else there
# (figure, \\resizebox, \\caption, prose) is about the page around the picture.
_DEFINES = re.compile(
    r"\\(?:usepackage|RequirePackage|PassOptionsToPackage|usetikzlibrary|usepgfplotslibrary"
    r"|tikzset|pgfplotsset|pgfkeys|tikzstyle|pgf(?:math\w*|declare\w*|setlayers|plotstableread)"
    r"|(?:re)?new(?:command|environment|length|counter|savebox|if)|providecommand|DeclareMathOperator"
    r"|DeclareRobustCommand|(?:New|Renew|Provide|Declare)(?:Document|ExpandableDocument)Command"
    r"|define(?:color\w*|spotcolor)|colorlet|[egx]?def|let|set(?:length|counter|mainfont|sansfont)|addtolength"
    r"|long|global|newdimen|newcount|newtoks|newbox|makeat(?:letter|other))(?![A-Za-z])\*?")
# Dropping these would cause a riddle later; dropping the exceptions would not.
_RIDDLE = re.compile(
    r"\\(?!(?:this)?pagestyle|(?:text|display|script)style|new(?:page|line|theorem)|set(?:stretch|list|beamer|caption))"
    r"(?:[A-Za-z]*(?:def|new|declare|define|style|set)[A-Za-z]*|input|include|[A-Za-z]*@[A-Za-z@]*)(?![A-Za-z])", re.I)
_PREVIEW = ("\\usepackage{tikz}\n\\usepackage[active,tightpage]{preview}\n"
            "\\PreviewEnvironment{tikzpicture}\n\\setlength\\PreviewBorder{4pt}\n")


def normalise_source(src: str) -> str:
    """A compilable document whose first page is exactly the one picture.

    * a bare tikzpicture gets a standalone document with common libraries;
      the definitions before it (\\usetikzlibrary, \\newcommand, ...) become the
      preamble. Prose and wrappers (figure, \\resizebox, \\caption) are dropped;
    * a `standalone` document is returned as it is;
    * any other class (article, beamer, ...) keeps its preamble *and* its body,
      since either may define styles; the preview package cuts out the picture.
      For beamer overlays that is the first step.

    More than one picture is an error: only page 1 is ever looked at, so the
    others would vanish without a word. Idempotent."""
    mask = _blank_comments(src)
    cls = _CLASS.search(mask)
    spans = _pictures(mask)
    if not cls:
        if len(spans) != 1:
            raise _count_error(len(spans))
        return _wrap(src, mask, *spans[0])
    begin = _BEGIN_DOC.search(mask, cls.end())
    if not begin:
        raise RenderError("tex", "the document has no \\begin{document}")
    options, name = (cls.group(1) or "").replace(" ", "").split(","), cls.group(2)
    if name == "standalone":
        # Without these options several pictures share one page, which is fine.
        paged = any(o.split("=")[0] in ("tikz", "multi") for o in options)
        if paged and len(spans) > 1:
            raise _count_error(len(spans))
        return src
    if _PREVIEW in src:
        return src
    spans = [s for s in spans if s[0] > begin.end()]
    if len(spans) != 1:
        raise _count_error(len(spans))
    return src[:begin.start()] + _PREVIEW + src[begin.start():]


def _count_error(n: int) -> RenderError:
    if n:
        return RenderError("tex", f"the source holds {n} tikzpictures; give one at a time")
    return RenderError("tex", "no \\begin{tikzpicture} ... \\end{tikzpicture} found")


def _wrap(src: str, mask: str, start: int, end: int) -> str:
    before, seen = _definitions(src[:start], mask[:start])
    # standalone[tikz] loads xcolor, so options asked for later would clash.
    asked = re.search(r"\\usepackage\s*\[([^\]]*)\]\s*\{xcolor\}", seen)
    out = [f"\\PassOptionsToPackage{{{asked.group(1) if asked else 'dvipsnames'}}}{{xcolor}}",
           "\\documentclass[tikz,border=4pt]{standalone}"]
    out += [f"\\usepackage{{{p}}}" for p in ("amsmath", "amssymb")
            if not re.search(r"\\usepackage[^{}]*\{[^}]*\b" + p + r"\b", seen)]
    if re.search(r"\\begin\s*\{(?:axis|(?:semilog[xy]|loglog)axis)\}", mask) and "pgfplots" not in seen:
        out.append("\\usepackage{pgfplots}\\pgfplotsset{compat=1.16}")
    out += [f"\\usetikzlibrary{{{LIBRARIES}}}", before.strip("\n"),
            "\\begin{document}", src[start:end], "\\end{document}\n"]
    return "\n".join(line for line in out if line)


def _definitions(before: str, mask: str) -> tuple:
    """The definitions among the text before a picture, twice: as written and
    with blanked comments. A definition is a command of _DEFINES with the
    arguments behind it. Other text is dropped, unless it defines something in
    a way not understood here; to drop that would only cause a riddle later."""
    kept, blank, at, m = [], [], 0, None
    while True:
        m = _DEFINES.search(mask, at)
        rest = mask[at:m.start() if m else len(mask)]
        odd = _RIDDLE.search(rest)
        if odd:
            raise RenderError("tex", f"{odd.group()} before the picture is not understood: "
                              "paste only the tikzpicture and its definitions")
        if not m:
            return "\n".join(kept), "\n".join(blank)
        end = _end_of_arguments(mask, m)
        kept.append(before[m.start():end])
        blank.append(mask[m.start():end])
        at = end


def _end_of_arguments(mask: str, m) -> int:
    """Where the command that `m` found ends: behind its [..] and {..}, for \\def
    and \\let also behind the name and parameters."""
    name, at = m.group().strip("\\*"), m.end()
    if name in ("long", "global"):          # prefixes: the next match goes on
        return at
    if name == "let":
        got = re.compile(r"\s*\\(?:[A-Za-z@]+|.)\s*=?\s*(?:\\(?:[A-Za-z@]+|.)|\S)").match(mask, at)
        return got.end() if got else at
    if name in ("def", "edef", "gdef", "xdef", "tikzstyle", "newdimen", "newcount", "newtoks", "newbox",
                "newif") or name.startswith(("set", "addto", "new", "renew", "provide", "New", "Renew", "Provide", "Declare")):
        got = re.compile(r"\s*\\(?:[A-Za-z@]+|.)").match(mask, at)      # \\newcommand\\x{..}
        at = got.end() if got else at
    if name in ("def", "edef", "gdef", "xdef", "tikzstyle"):              # #1#2, or {name}+=
        got = re.compile(r"(?:[^{}\\]|\\.)*(?=\{)").match(mask, at)
        at = got.end() if got else at
        if name == "tikzstyle":
            got = re.compile(r"\s*\{[^{}]*\}\s*\+?=\s*").match(mask, at)
            at = got.end() if got else at
    gap = re.compile(r"[ \t]*\n?[ \t]*" if re.match("(?i)(re)?new|provide|declare", name) else r"[ \t]*")
    while True:
        space = gap.match(mask, at).end()
        if mask[space:space + 1] not in ("[", "{"):
            return at
        end = _closing(mask, space)
        if end < 0:
            raise RenderError("tex", f"\\{name} before the picture has unbalanced braces: "
                              "paste only the tikzpicture and its definitions")
        at = end


def _closing(mask: str, start: int) -> int:
    """Behind the bracket or brace that closes the one at `start`, or -1."""
    square, depth, i = mask[start] == "[", 0, start
    while i < len(mask):
        if mask[i] == "\\":
            i += 2
            continue
        depth += (mask[i] == "{") - (mask[i] == "}")
        if depth < 0:
            return -1
        if depth == 0 and i > start and mask[i] == ("]" if square else "}"):
            return i + 1
        i += 1
    return -1


def _blank_comments(src: str) -> str:
    """Same length, comments replaced by blanks: positions stay valid."""
    return re.sub(r"\\.|%[^\n]*",
                  lambda m: m.group() if m.group()[0] == "\\" else " " * len(m.group()),
                  src, flags=re.S)


def _pictures(mask: str) -> list:
    """(start, end) of every outermost tikzpicture."""
    spans, depth, start = [], 0, 0
    for m in _PICTURE.finditer(mask):
        if m.group(1) == "begin":
            start = start if depth else m.start()
            depth += 1
        else:
            depth -= 1
            if depth < 0:
                break
            if depth == 0:
                spans.append((start, m.end()))
    if depth:
        raise RenderError("tex", "\\begin{tikzpicture} and \\end{tikzpicture} do not match")
    return spans
