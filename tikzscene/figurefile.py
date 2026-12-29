"""One figure in one .tex file: read it, and write the picture back.

Only the picture itself (from \\begin{tikzpicture} to \\end{tikzpicture}) is ever
replaced; every other character of the file stays. A write needs the fingerprint
of the text it was based on, so a change made elsewhere is never overwritten
unnoticed.
"""
from __future__ import annotations

import hashlib
import os
import re
import tempfile
from pathlib import Path

from .model import HEADER, SceneError
from .parse import NotOurDialect, from_tikz
from .serialize import to_tikz

MAX_FILE = 200 * 1024
LIBRARIES = ("arrows.meta", "shapes.geometric")
_BEGIN = re.compile(r"\\begin\s*\{tikzpicture\}")
_END = re.compile(r"\\end\s*\{tikzpicture\}")
_COMMENT = re.compile(r"(?<!\\)((?:\\\\)*)(%[^\n]*)")


class FileError(Exception):
    def __init__(self, kind, message):
        super().__init__(message)
        self.kind = kind                    # "unsuitable" | "changed" | "io"


def _masked(text):
    """The text with comments blanked out, every position unchanged."""
    return _COMMENT.sub(lambda m: m.group(1) + " " * len(m.group(2)), text)


def find_picture(text):
    """(start, end) of the only picture, or None in an empty file."""
    seen = _masked(text)
    begins, ends = list(_BEGIN.finditer(seen)), list(_END.finditer(seen))
    if not begins and not ends and not text.strip():
        return None
    if len(begins) != 1 or len(ends) != 1 or ends[0].start() < begins[0].end():
        n = len(begins)
        raise FileError("unsuitable", (
            "This file holds no tikzpicture." if not n else
            f"This file holds {n} pictures. Put each into a file of its own and use \\input." if n > 1 else
            "The tikzpicture in this file is not complete."))
    start, end = begins[0].start(), ends[0].end()
    before = text[:start].rstrip()
    if before.endswith(HEADER):             # our own comment line belongs to the picture
        start = len(before) - len(HEADER)
    return start, end


def put_picture(text, scene):
    """The file's text with its picture replaced by the scene."""
    tikz, at = to_tikz(scene), find_picture(text)
    if "\r\n" in text:
        tikz = tikz.replace("\n", "\r\n")
    if at is None:
        return tikz
    out = text[:at[0]] + tikz.rstrip("\r\n") + text[at[1]:]
    return _with_libraries(out)


def _with_libraries(text):
    """A complete document must load what our pictures need."""
    seen = _masked(text)
    body = re.search(r"\\begin\s*\{document\}", seen)
    if not body:
        return text                         # a fragment for \input: the main file loads them
    loaded = {n.strip() for m in re.finditer(r"\\usetikzlibrary\s*\{([^}]*)\}", seen[:body.start()])
              for n in m.group(1).split(",")}
    missing = [n for n in LIBRARIES if n not in loaded]
    if not missing:
        return text
    eol = "\r\n" if "\r\n" in text else "\n"
    return (text[:body.start()] + "\\usetikzlibrary{" + ",".join(missing) + "}" + eol
            + text[body.start():])


class FigureFile:
    def __init__(self, path):
        self.path = Path(path).expanduser().resolve()
        if not self.path.parent.is_dir():
            raise FileError("io", f"There is no folder {self.path.parent}")
        self.read()                         # refuse an unsuitable file at once

    def _load(self):
        try:
            data = self.path.read_bytes()
        except FileNotFoundError:
            return b"", "", "utf-8"
        except OSError as exc:
            raise FileError("io", f"Cannot read {self.path.name}: {exc.strerror or exc}") from None
        if len(data) > MAX_FILE:
            raise FileError("unsuitable", f"{self.path.name} is larger than {MAX_FILE // 1024} kB.")
        for encoding in ("utf-8", "latin-1"):
            try:
                return data, data.decode(encoding), encoding
            except UnicodeDecodeError:
                pass

    def read(self):
        """{"name", "path", "base", "text", "scene"}: scene is None for foreign TikZ."""
        data, text, _ = self._load()
        at = find_picture(text)
        scene = {"version": 1, "nodes": [], "edges": []} if at is None else _ours(text[at[0]:at[1]])
        return {"name": self.path.name, "path": str(self.path), "base": _hash(data),
                "text": text.replace("\r\n", "\n"), "scene": scene}

    def write(self, scene, base, overwrite=False):
        """Returns {"base", "backup"}. backup names the copy that was kept, if any."""
        data, text, encoding = self._load()
        changed = _hash(data) != base
        if changed and not overwrite:
            raise FileError("changed", f"{self.path.name} was changed by another program since it was opened.")
        new = put_picture(text, scene)
        try:
            out = new.encode(encoding)
        except UnicodeEncodeError:
            raise FileError("unsuitable", f"{self.path.name} is stored as {encoding}, which lacks a "
                                          "character of this figure. Convert the file to UTF-8 first.") from None
        at = find_picture(text)
        backup = None
        try:
            if data and (changed or (at and _ours(text[at[0]:at[1]]) is None)):
                backup = self._keep(data)   # hand-written TikZ is not lost, ever
            self._replace(out)
        except OSError as exc:
            raise FileError("io", f"Cannot write {self.path.name}: {exc.strerror or exc}") from None
        return {"base": _hash(out), "backup": backup}

    def _keep(self, data):
        for n in range(1, 1000):
            p = self.path.with_name(self.path.name + ".bak" + (str(n) if n > 1 else ""))
            try:
                with open(p, "xb") as f:
                    f.write(data)
                return p.name
            except FileExistsError:
                if p.read_bytes() == data:
                    return p.name
        raise OSError("too many .bak files")

    def _replace(self, data):
        fd, tmp = tempfile.mkstemp(prefix=".tikz-", dir=self.path.parent)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            mode = self.path.stat().st_mode & 0o777 if self.path.exists() else 0o644
            os.chmod(tmp, mode)
            os.replace(tmp, self.path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def _ours(tikz):
    try:
        return from_tikz(tikz)
    except (NotOurDialect, SceneError):
        return None
