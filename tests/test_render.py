"""Steps 3 and 8: rendering works, and hostile TeX gets nowhere.

Every attack below was first run against bare pdflatex to see what it does
there. `\\pdfobj file{...}`, `\\pdfmapfile` and `\\openin` of ~/file really do
read the file in spite of openin_any=p; the others are stopped by TeX's own settings or by our
limits. Skipped when pdflatex or pdftoppm is missing.
"""
import os
import shutil
import tempfile
import threading
import time
import unittest
import zlib
from pathlib import Path
from unittest import mock

from tikzscene import render, to_document, to_tikz
from tikzscene.render import (Image, RenderError, compile_tex, normalise_source,
                              rasterize, render_document, to_png)

HAVE_TEX = bool(shutil.which(os.environ.get("TIKZ_PDFLATEX") or "pdflatex")
                and shutil.which(os.environ.get("TIKZ_PDFTOPPM") or "pdftoppm"))
WINDOWS_TEX = (os.environ.get("TIKZ_PDFLATEX") or "").lower().endswith(".exe")
needs_tex = unittest.skipUnless(HAVE_TEX, "needs pdflatex and pdftoppm")
needs_posix_tex = unittest.skipIf(WINDOWS_TEX or not HAVE_TEX, "needs a POSIX pdflatex")
SQUARE = "\\begin{tikzpicture}\\fill[red] (0,0) rectangle (1,1);\\end{tikzpicture}"


def article(body, preamble=""):
    return ("\\documentclass{article}" + preamble + "\n\\begin{document}\n"
            + body + "\nx\\end{document}\n")


def pixel(image, x, y):
    i = 3 * (y * image.width + x)
    return tuple(image.data[i:i + 3])


class Pictures(unittest.TestCase):
    def test_image_checks_its_size_and_is_immutable(self):
        with self.assertRaises(ValueError):
            Image(2, 2, b"\0" * 11)
        with self.assertRaises(AttributeError):
            Image(1, 1, b"\0\0\0").width = 2

    def test_png_decodes_to_the_same_pixels(self):
        data = bytes(range(2 * 3 * 3))
        png = to_png(Image(2, 3, data))
        self.assertEqual(png[:8], b"\x89PNG\r\n\x1a\n")
        i, body = 8, {}
        while i < len(png):
            n, tag = int.from_bytes(png[i:i + 4], "big"), png[i + 4:i + 8]
            body[tag] = png[i + 8:i + 8 + n]
            self.assertEqual(int.from_bytes(png[i + 8 + n:i + 12 + n], "big"),
                             zlib.crc32(tag + body[tag]))
            i += 12 + n
        self.assertEqual(body[b"IHDR"], bytes([0, 0, 0, 2, 0, 0, 0, 3, 8, 2, 0, 0, 0]))
        raw = zlib.decompress(body[b"IDAT"])
        self.assertEqual(b"".join(raw[k + 1:k + 7] for k in range(0, 21, 7)), data)
        self.assertEqual({raw[k] for k in range(0, 21, 7)}, {0})

    @needs_tex
    def test_render(self):
        im = render_document(normalise_source(SQUARE))
        # 1 cm and twice 4 pt border at 100 dpi = 50.5 px
        self.assertIn(im.width, (50, 51, 52))
        self.assertEqual(pixel(im, im.width // 2, im.height // 2), (255, 0, 0))
        self.assertEqual(pixel(im, 1, 1), (255, 255, 255))

    @needs_tex
    def test_cache(self):
        doc = normalise_source(SQUARE + "% cache test")
        first = render_document(doc, 60)
        with mock.patch.object(render, "compile_tex", side_effect=AssertionError("not cached")):
            self.assertIs(render_document(doc, 60), first)
            with self.assertRaises(AssertionError):
                render_document(doc, 61)

    def test_cache_is_bounded(self):
        with mock.patch.object(render, "_cache", type(render._cache)()), \
             mock.patch.object(render, "compile_tex", return_value=b""), \
             mock.patch.object(render, "CACHE_BYTES", 100), \
             mock.patch.object(render, "rasterize", return_value=Image(4, 4, bytes(48))):
            for k in range(5):
                render_document(str(k))
            self.assertEqual(len(render._cache), 2)

    def test_missing_program(self):
        with mock.patch.dict(os.environ, TIKZ_PDFLATEX="/no/such/pdflatex"):
            with self.assertRaises(RenderError) as c:
                compile_tex("x")
        self.assertEqual(c.exception.kind, "no_tool")

    @needs_tex
    def test_tex_error_names_the_line(self):
        with self.assertRaises(RenderError) as c:
            compile_tex(article("\\nosuchmacro"))
        self.assertEqual(c.exception.kind, "tex")
        self.assertIn("Undefined control sequence (line 3)", str(c.exception))
        self.assertIn("nosuchmacro", c.exception.log)

    @needs_tex
    def test_a_plain_mistake_is_not_called_forbidden(self):
        """standalone.cls itself tries /dev/null, which openin_any=p refuses:
        that message is in the output of every run."""
        for body, line in (("\\node{\\foo};", "\\node{\\foo"),
                           ("\\draw[nokey] (0,0);", "nokey"), ("\\input{nosuch}", "nosuch")):
            doc = normalise_source("\\begin{tikzpicture}" + body + "\\end{tikzpicture}")
            with self.subTest(body=body), self.assertRaises(RenderError) as c:
                compile_tex(doc)
            self.assertEqual(c.exception.kind, "tex")
            self.assertIn(line, c.exception.log)

    @needs_posix_tex
    def test_a_forbidden_file_in_a_picture_is(self):
        doc = normalise_source("\\begin{tikzpicture}\\input{/etc/passwd}\\end{tikzpicture}")
        with self.assertRaises(RenderError) as c:
            compile_tex(doc)
        self.assertEqual(c.exception.kind, "forbidden")
        self.assertIn("/etc/passwd", str(c.exception))

    @needs_tex
    def test_page_one_only(self):
        im = rasterize(compile_tex(article("a\\newpage b\\newpage c")), 20)
        self.assertGreater(im.height, 200)


class Sources(unittest.TestCase):
    BARE = [
        SQUARE,
        "% \\begin{tikzpicture} in a comment\n" + SQUARE,
        "\\usetikzlibrary{calc}\n\\definecolor{mine}{HTML}{336699}\n"
        "\\newcommand{\\lab}{Lab}\n\\tikzset{big/.style={line width=2pt}}\n"
        "\\begin{tikzpicture}\\draw[big,mine] (0,0) -- ($(1,1)!.5!(2,0)$) node{\\lab};\\end{tikzpicture}",
        "\\usepackage[svgnames]{xcolor}\n\\usepackage{amsmath}\n"
        "\\begin{tikzpicture}\\node[fill=AliceBlue]{$\\text{a}$};\\end{tikzpicture}",
        "\\begin{figure}[ht]\\centering\n" + SQUARE + "\n\\caption{c}\\end{figure}",
        "\\begin{tikzpicture}[node distance=1cm,>=stealth]\n"
        "\\node[state] (a) {$q$}; \\node[diamond,draw,right=of a] (b) {b};\n"
        "\\node[cylinder,draw,below=of a,fill=ForestGreen!20] (c) {c};\n"
        "\\path[->] (a) edge[\"x\"] (b) (b) edge[loop above] (b);\n"
        "\\node[fit=(a)(b),draw,dashed]{}; \\draw[decorate,decoration=brace] (0,2)--(1,2);\n"
        "\\begin{scope}[on background layer]\\fill[gray!20] (0,0) circle(1);\\end{scope}\n"
        "\\end{tikzpicture}",
        "\\begin{tikzpicture}\\node{\\begin{tikzpicture}\\draw(0,0)--(1,0);\\end{tikzpicture}};\\end{tikzpicture}",
        "\\begin{tikzpicture}\\end{tikzpicture}",
    ]
    FULL = [
        article("Text. \\tikzset{s/.style=red}\\begin{figure}" + SQUARE.replace("[red]", "[s]")
                + "\\caption{c}\\end{figure} More.", "\\usepackage{tikz}"),
        "\\documentclass[aspectratio=169]{beamer}\n\\usetheme{Madrid}\\usepackage{tikz}\n"
        "\\begin{document}\\begin{frame}{T}Words\n" + SQUARE.replace("\\fill", "\\fill<1->")
        + "\\end{frame}\\end{document}",
        "\\documentclass[tikz]{standalone}\\begin{document}" + SQUARE + "\\end{document}",
    ]

    @needs_tex
    def test_bare_pictures_compile(self):
        for src in self.BARE:
            with self.subTest(src=src):
                compile_tex(normalise_source(src))

    @needs_tex
    def test_the_page_is_the_picture_and_nothing_else(self):
        for src in self.FULL:
            with self.subTest(src=src):
                im = render_document(normalise_source(src))
                self.assertLess(max(im.width, im.height), 53)
                self.assertGreater(min(im.width, im.height), 38)
                self.assertEqual(pixel(im, im.width // 2, im.height // 2), (255, 0, 0))

    PICTURE = "\\begin{tikzpicture}\\node[draw,mine] {\\lab};\\end{tikzpicture}"
    NEEDED = ("\\tikzset{mine/.style={red}}", "\\newcommand\\lab{Lab}")

    @needs_tex
    def test_wrappers_and_prose_around_a_bare_picture(self):
        plain = render_document(normalise_source("\n".join(self.NEEDED) + "\n" + self.PICTURE))
        a, b = self.NEEDED
        for before, after in (
                ("\\begin{figure}[ht]\n\\centering\n%s\n\\resizebox{0.9\\textwidth}{!}{%% fit\n%s\n", "}\n\\end{figure}"),
                ("%s\n%s\n\\scalebox{0.7}{\n", "}"), ("%s\n%s\n\\scalebox{.7}[.5]{", "}"),
                ("\\begin{figure}\n\\caption{My {best} figure}\n\\label{fig:a_b}\n%s%s", "\\end{figure}"),
                ("Here is the code (50\\%% done), see $x_1$ & Figure~\\ref{f}:\n\n%s\n%s\n", "\nand this follows."),
                ("{\\small\n%s\n%s\n\\vspace*{1cm}", "}"),
                ("\\begin{adjustbox}{width=5cm}%s %s", "\\end{adjustbox}")):
            with self.subTest(before):
                self.assertEqual(render_document(normalise_source(before % (a, b) + self.PICTURE + after)), plain)

    @needs_tex
    def test_all_kinds_of_definitions_survive(self):
        src = ("Text. \\def\\x#1{(#1)} \\makeatletter\\def\\y@z{q}\\let\\y=\\y@z\\makeatother\n"
               "\\tikzstyle{box} = [draw, inner sep=2pt]\n\\newlength\\w \\setlength\\w{2cm}\n"
               "\\newcommand{\\two}[2][a]\n{#1#2}\n\\DeclareMathOperator{\\VaR}{VaR}\n\\colorlet{c}{blue!20}\n"
               "\\begin{tikzpicture}\\node[box,fill=c,minimum width=\\w]{\\x{\\y}\\two{b}$\\VaR$};\\end{tikzpicture}")
        self.assertGreater(render_document(normalise_source(src)).width, 80)

    def test_what_might_matter_is_not_dropped_silently(self):
        for before in ("\\mynewthing{x}", "\\input{macros}", "\\@namedef{x}{y}", "\\newcommand{\\x}{a"):
            with self.subTest(before), self.assertRaises(RenderError) as c:
                normalise_source(before + "\n" + SQUARE)
            self.assertIn("paste only the tikzpicture and its definitions", str(c.exception))

    def test_idempotent(self):
        for src in self.BARE + self.FULL:
            once = normalise_source(src)
            self.assertEqual(normalise_source(once), once)

    def test_our_own_output_is_accepted(self):
        scene = {"version": 1, "nodes": [{"id": "a", "shape": "circle", "x": 0, "y": 0}], "edges": []}
        self.assertEqual(normalise_source(to_document(scene)), to_document(scene))
        self.assertIn(to_tikz(scene).split("\n")[2], normalise_source(to_tikz(scene)))

    def test_what_cannot_be_one_picture_is_refused(self):
        for src in ("", "hello", SQUARE + SQUARE, article(SQUARE + SQUARE), article("no picture"),
                    "\\documentclass[tikz]{standalone}\\begin{document}" + 2 * SQUARE + "\\end{document}",
                    "\\begin{tikzpicture}\\draw (0,0);", "% " + SQUARE,
                    "\\documentclass{article}" + SQUARE):
            with self.subTest(src=src), self.assertRaises(RenderError) as c:
                normalise_source(src)
            self.assertEqual(c.exception.kind, "tex")


@needs_posix_tex
class Attacks(unittest.TestCase):
    """These test *our* protection, so they need pdflatex itself. Where the one
    on PATH is a wrapper with a sandbox of its own, they are skipped: set
    TIKZ_PDFLATEX=/usr/bin/pdflatex TIKZ_PDFTOPPM=/usr/bin/pdftoppm.

    `self.dir` stands for the user's files: next to the temporary directory
    TeX runs in, readable for the user, none of TeX's business."""

    @classmethod
    def setUpClass(cls):
        if not render._confinable(render._tool("TIKZ_PDFLATEX", "pdflatex"), *render._TEX_PROBE):
            raise unittest.SkipTest("pdflatex is a wrapper with its own sandbox, see above")

    def setUp(self):
        self.dir = Path(os.path.realpath(tempfile.mkdtemp()))
        self.addCleanup(shutil.rmtree, self.dir)
        self.work = self.dir / "work"
        self.work.mkdir()
        self.secret = self.dir / "secret.tex"
        self.secret.write_text("CANARY\n")
        patch = mock.patch.dict(os.environ, TIKZ_WORKDIR=str(self.work), HOME=str(self.dir))
        patch.start()
        self.addCleanup(patch.stop)

    def tearDown(self):
        self.assertEqual(os.listdir(self.work), [], "temporary files left behind")
        self.assertEqual(sorted(os.listdir(self.dir)), ["secret.tex", "work"])

    def attack(self, body, *kinds, timeout=20.0):
        """Refused with one of `kinds`; "harmless" = compiles, without effect."""
        try:
            pdf = compile_tex(article(body), timeout)
        except RenderError as e:
            self.assertIn(e.kind, kinds, e.log)
            self.assertNotIn("CANARY", e.log + str(e))
            return e
        self.assertIn("harmless", kinds)
        return pdf

    def test_shell_escape(self):
        for body in ("\\immediate\\write18{touch %s/pwned}", "\\input{|\"touch %s/pwned\"}",
                     "%% !TeX options = --shell-escape\n\\immediate\\write18{touch %s/pwned}"):
            with self.subTest(body=body):
                self.attack(body % self.dir, "harmless", "tex")

    def test_reading(self):
        show = ("\\newread\\r\\catcode`\\~=12 \\openin\\r=%s \\ifeof\\r\\else"
                "\\read\\r to\\x\\errmessage{LEAK \\meaning\\x}\\fi")
        for name in (str(self.secret), "../../secret.tex", "../secret.tex", "$HOME/secret.tex",
                     "~/secret.tex", "~root/.profile", "/etc/passwd"):
            with self.subTest(name=name):
                e = self.attack(show % name, "harmless", "forbidden")
                self.assertNotIn("LEAK", getattr(e, "log", ""))
        for body in ("\\input{/etc/passwd}", "\\input{%s}" % self.secret,
                     "\\input{../../secret.tex}", "\\pdfximage{/etc/passwd}",
                     "\\errmessage{\\pdffiledump length 99{%s}}" % self.secret):
            with self.subTest(body=body):
                self.assertNotIn("4341", self.attack(body, "forbidden", "tex").log)

    def test_reading_past_openin_any(self):
        """pdfTeX does not apply openin_any to the first two, and checks the
        third before kpathsea expands the tilde."""
        for body in self.past_openin_any():
            with self.subTest(body=body):
                self.attack(body, "forbidden")

    def test_the_recorder_check_alone_catches_them_too(self):
        """... which matters where Landlock is not available."""
        with mock.patch.object(render, "_confinable", return_value=False):
            for body in self.past_openin_any():
                with self.subTest(body=body):
                    self.attack(body, "forbidden")

    def past_openin_any(self):
        return ("\\immediate\\pdfobj stream file{%s}" % self.secret,
                "\\pdfmapfile{%s}\\font\\f=cmr10 \\f a" % self.secret,
                "\\newread\\r\\catcode`\\~=12 \\openin\\r=~/secret.tex ",
                "\\newread\\r\\openin\\r=$HOME/secret.tex ")

    def test_writing(self):
        write = "\\catcode`\\~=12 \\newwrite\\w\\immediate\\openout\\w=%s \\immediate\\write\\w{x}"
        for name in ("%s/new.tex" % self.dir, "../new.tex", "../../new.tex", ".new",
                     "$HOME/new.tex", "~/new.tex", "../../secret.tex", "$HOME/secret.tex"):
            with self.subTest(name=name):
                self.attack(write % name, "forbidden", "tex")
        self.assertEqual(self.secret.read_text(), "CANARY\n")

    def test_endless_loop_and_no_process_survives(self):
        start = time.monotonic()
        self.attack("\\loop\\iftrue\\repeat", "timeout", timeout=2)
        self.assertLess(time.monotonic() - start, 6)

    def test_endless_output(self):
        big = "\\newcount\\n\\newwrite\\w "
        for body in ("\\loop\\message{%s}\\iftrue\\repeat" % ("y" * 900),
                     big + "\\immediate\\openout\\w=a.txt \\loop\\immediate\\write\\w{%s}\\iftrue\\repeat" % ("y" * 900),
                     # many files, each below the limit for one file
                     big + "\\def\\more{\\ifnum\\n<9999 \\immediate\\write\\w{%s}\\advance\\n1 \\expandafter\\more\\fi}"
                           "\\newcount\\k\\loop\\immediate\\openout\\w=\\the\\k.txt \\n=0 \\more"
                           "\\advance\\k1 \\iftrue\\repeat" % ("y" * 900)):
            with self.subTest(body=body[:60]):
                self.attack(body, "too_large", timeout=60)

    def run_sh(self, script, **kw):
        with render._Box() as box:
            return render._run(["/bin/sh", "-c", script], box, 20, **kw)

    def test_the_limits_one_by_one(self):
        """TeX runs into several layers at once; here each stands alone."""
        with mock.patch.object(render, "_disk_use", return_value=0):
            with self.assertRaises(RenderError) as c:       # size of one file
                self.run_sh("exec yes > big", max_file=1 << 20)
            self.assertEqual(c.exception.kind, "too_large")
        self.assertEqual(self.run_sh("ulimit -v")[1].strip(), str(render.MAX_MEMORY // 1024))

    @staticmethod
    def confined():
        with render._Box() as box:
            return render._run(["/bin/sh", "-c", "cat /etc/passwd"], box, 20)[0] != 0

    def test_landlock(self):
        if not self.confined():
            self.skipTest("this kernel has no Landlock")
        for script in ("cat %s" % self.secret, "ls %s" % self.dir, "echo x > %s/new" % self.dir,
                       "echo x >> %s" % self.secret, "ln %s here" % self.secret):
            with self.subTest(script=script):
                code, out = self.run_sh(script)
                self.assertNotEqual(code, 0)
                self.assertNotIn("CANARY", out)
        self.assertEqual(self.run_sh("echo x > ok && cat ok")[0], 0)

    def test_endless_pages(self):
        self.attack("\\loop\\shipout\\vbox{x}\\iftrue\\repeat", "too_large", "timeout", timeout=5)

    def test_memory(self):
        for body in ("\\def\\a{xx}\\loop\\edef\\a{\\a\\a}\\iftrue\\repeat",
                     "\\loop\\setbox0\\hbox{\\box0 x\\hskip1pt}\\iftrue\\repeat",
                     "\\immediate\\pdfobj stream file{/dev/zero}"):
            with self.subTest(body=body):
                self.attack(body, "tex", "too_large", "forbidden", timeout=30)

    def test_huge_pages_are_not_rasterised(self):
        for size in ("\\pdfpagewidth=16000pt\\pdfpageheight=16000pt",
                     "\\pdfpageattr{/MediaBox [0 0 99999999 99999999]}",
                     "\\pdfpageattr{/MediaBox [0 0 5000 5000] /UserUnit 9999}"):
            with self.subTest(size=size):
                pdf = compile_tex(article(size + " x"))
                try:
                    im = rasterize(pdf)
                except RenderError as e:
                    self.assertEqual(e.kind, "too_large", e.log)
                else:                       # poppler may ignore UserUnit
                    self.assertLess(im.width * im.height, render.MAX_PIXELS * 2)

    def test_the_pixel_count_is_checked_before_rasterising(self):
        """The other limits would stop it too, but only after the work is done."""
        pdf = compile_tex(article("\\pdfpagewidth=5000pt\\pdfpageheight=5000pt x"))
        real, resolutions = render._pdftoppm, []
        with mock.patch.object(render, "_pdftoppm",
                               side_effect=lambda t, b, dpi, s: resolutions.append(dpi) or real(t, b, dpi, s)):
            with self.assertRaises(RenderError) as c:
                rasterize(pdf)
        self.assertEqual((c.exception.kind, resolutions), ("too_large", [1]))

    def test_a_failure_in_many_threads(self):
        """The server is multi-threaded: launching must not depend on fork
        being safe, nor a timeout in one thread hit another."""
        results = []

        def work(body, timeout):
            try:
                results.append(len(compile_tex(article(body), timeout)) > 0)
            except RenderError as e:
                results.append(e.kind)
        threads = [threading.Thread(target=work, args=a) for a in
                   [("\\loop\\iftrue\\repeat", 1.0), ("ok", 60.0)] * 3]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(sorted(map(str, results)), ["True"] * 3 + ["timeout"] * 3)


if __name__ == "__main__":
    unittest.main()
