# TikZ Studio

Draw a figure and get its TikZ, or paste TikZ and tune it with the mouse. One small local program; nothing leaves your computer.

![A small automaton with a loop and right-angle arrows, drawn from an empty sheet, with the code written along the way](docs/images/demo.gif)

* **Draw** shapes, labels and arrows. The TikZ code is written along the way.
* **Go back.** Open the code again, a year later, and carry on with the mouse. No extra project file.
* **Import** TikZ that somebody else wrote, with loops and styles. TeX itself reports the positions, and the result is compared with the original.

**[Try it online](https://hamedkhalilian.github.io/tikz-studio/)**, nothing to install: drawing, code and export work there, and figures stay in your browser. The TeX preview and the import need the local version below.

[Full demo video (1:02)](docs/demo.mp4) · [How it works, explained from the beginning (PDF)](docs/paper/tikz-studio.pdf)

It is young: rectangles, circles, ellipses, diamonds, points, text (also turned and scaled), straight, bent, free or right-angled lines and arrows, loops, free curves and polygons. Function plots cannot be written as functions; an import takes them in as the curves they draw. Tested on Linux with Chrome; Windows with WSL has not been tested systematically.

## Start (Windows with WSL, or Linux)

Once, in the WSL/Ubuntu terminal:

```bash
sudo apt install python3 poppler-utils texlive-latex-extra texlive-pictures texlive-fonts-recommended
```

Then, from this folder:

```bash
python3 -m tikzscene.server
```

Open the address it prints (http://127.0.0.1:8765/) in Chrome or Edge. Stop with Ctrl+C.
The line at the bottom right of the page says whether TeX and the local model were found.

Without a server, `tikzscene/studio.html` also opens by double click: drawing and code work, preview and import do not.

### Drawing in one minute

| To | Do |
|---|---|
| draw a box, a rounded box, an ellipse, a diamond | press `R`, `O`, `E` or `D`, then drag |
| draw a line between any two places | press `L` and drag; or click, click, click for several segments, `Esc` ends it |
| draw a free form, such as a manifold | press `B` and drag; pull its dots, pull a small dot to add one, double-click a dot to remove it. **Closed** off makes it an open curve |
| place a dot, such as a vertex of a graph | press `P` and click |
| draw several in a row | double-click the tool (or `Shift` with its key); `Esc` leaves it |
| write a label | just type after drawing, or double-click a shape; Enter keeps the text. TeX such as `$\Delta r$` works. |
| draw an arrow | press `G`, then drag from one shape to another, or to an empty place |
| write above and below an arrow | double-click it for the first text, use **Other side** in the panel for the second. Formulas as in TeX: `$\frac{a}{b}$` |
| choose the arrowheads and the line | click the arrow: 12 kinds of tip for each end (hooks, bar, two heads, dots ...), dashed, dotted, double. Borders can be dashed, too |
| bend an arrow | pull the dot in its middle |
| make it go round a corner | click it, then **Way** in the panel: across first, or up or down first |
| let an arrow leave and arrive in a direction of your own | **Way**, the curved button; then pull the two handles, or type the degrees and the **Swing** |
| round the corners | **Corners** in the panel, in pt: boxes, polygons and right-angled arrows |
| turn or scale a text or a shape | **Turn** and **Scale** in the panel |
| shape a curve piece by piece | click it, tick **Handles**, and pull them |
| keep an arrow away from its shape | **Start gap** and **End gap** |
| make something transparent | **Opacity**, in percent |
| draw a loop | press `G`, drag out of a shape and back into it; its dot moves it to another side |
| set a line width or a size exactly | type it in the panel: `0.65` pt, `1.234` cm. Dragging stays on whole millimetres |
| draw a polygon | press `B`, set **Roundness** to 0 |
| move the text of an arrow | drag it along the arrow, or over to the other side; **Label side** puts it above, below, left or right of its point |
| find what lies on each other | click the notice "2 overlaps" at the bottom left; **Free spot for label** moves a text away |
| copy a shape | `Ctrl+D` |

**Export** saves the drawing as SVG (transparent) or PNG (white, 3x size). It is made from the canvas, so labels are close to LaTeX but not exact; for exact text use **Download .tex**.

### Editing a file in place

```bash
python3 -m tikzscene.server --file figures/flow.tex --open
```

**Save** (Ctrl+S) then writes the picture back into that file. Everything outside the `tikzpicture` stays as it is; a complete document gets the two TikZ libraries if it lacks them. The file must hold exactly one picture (or be empty or new). A file that another program changed in the meantime is not overwritten without asking, and hand-written TikZ is kept as `flow.tex.bak` before it is replaced.

### Optional: a local model for import

Import works without one: TeX itself measures the picture and tells the label texts.
A model is asked only for texts that TeX could not tell, and for pictures that TeX could not measure. Start without it.

```bash
curl -fsSL https://ollama.com/install.sh | sh      # inside WSL
ollama pull qwen2.5-coder:7b                        # 4.7 GB download, about 5.4 GB of free memory
```

| Setting (environment variable) | Meaning |
|---|---|
| `TIKZ_LLM_MODEL` | another model, e.g. `qwen2.5-coder:3b`: smaller and faster |
| `TIKZ_LLM_BASE` | another address. Only this machine is accepted unless `TIKZ_LLM_ALLOW_REMOTE=1`. |
| `TIKZ_PDFLATEX`, `TIKZ_PDFTOPPM` | other programs than those on `PATH` |
| `TIKZ_WORKDIR` | where TeX's temporary folders go |

Install Ollama **inside** WSL: by default WSL does not reach an Ollama that runs on the Windows side through 127.0.0.1.

## How it works

```
canvas  <->  scene (JSON)  --E-->  TikZ  --pdflatex-->  picture
                  ^                                        |
                  |                                     compare
foreign TikZ --TeX tells positions, colours, lines, texts--+
             --local model: only the texts still missing
```

The scene is the only truth; canvas and code are two views of it.
An import is never believed because a program says so: the result is compiled and compared with a compilation of your original.

| Result | Meaning | Canvas |
|---|---|---|
| exact | TikZ Studio's own code, read back without a model | replaced |
| matched | compiled, and the comparison found no difference | replaced |
| approximate | something differs, perhaps a lot; the message says what is known | you decide, side by side |
| render-only | no usable scene | unchanged |

| File in `tikzscene/` | Role |
|---|---|
| `scene.schema.json`, `model.py` | what a scene is, and the check |
| `serialize.py`, `parse.py` | E: scene to TikZ, and its exact inverse D |
| `render.py` | TeX to pixels, with the source treated as hostile |
| `oracle.py` | do two pictures show the same? |
| `labels.py` | labels the browser cannot set (tables, `\parbox`, font sizes): TeX sets them, the canvas shows the picture |
| `llm.py`, `importer.py` | the local model; measure, ask for what is missing, check, repeat |
| `server.py`, `studio.html` | the local web server; the editor |

`CONTRACT.md` holds the interfaces between them.

## What is guaranteed, and what is not

* `from_tikz(to_tikz(m)) == m` for every valid scene `m`.
* A valid scene compiles if its labels are ordinary text that pdfLaTeX has characters for. Farsi, Greek letters and signs like ≤ typed directly do not compile (the editor says so); mathematics in `$...$` does.
* **"matched" is strong evidence, not a proof.** Differences of a few pixels can escape. The docstring of `oracle.py` lists the known cases with numbers.
* A scene knows rectangles, circles, ellipses, diamonds, points, text, straight, bent or right-angled lines between them, loops, and curves and polygons through given places or with control points, all with any line width; shapes and texts can be turned, scaled and have a double border. Importing takes in all of these, also arcs, plots, braces and other decorated lines, as the curves that they draw. Other node shapes (stars, clouds), patterns, shadings, clipping, dash patterns and tip sizes of your own cannot be expressed. Such pictures end as approximate or render-only.
* **An import looks like the original, but does not always behave like it.** A line that does not run from centre to centre becomes a curve of its own and does not follow when you move its shapes. The message after the import says so.
* TeX runs without shell access, confined to its own folder, with limits on time, memory and output. The confinement needs Linux or WSL with a Linux TeX. **With a Windows MiKTeX (`pdflatex.exe`) most of it does not apply**; use that only for your own files. That setup has not been tested.

## Tried on real figures (24 December 2026, before curves, polygons, loops and right angles)

2,031 pictures from public collections (PetarV-/TikZ, janosh/diagrams, walmes/Tikz, MartinThoma/LaTeX-examples,
xinychen/awesome-latex-drawing) and the examples of the TikZ manual. 1,561 compiled here, and in 980 TeX found nodes to measure.
Imported **without a model**, typically in about 3 seconds:

| | matched | only the arrowheads differ | approximate | only partly | no usable scene | error in the source |
|---|---|---|---|---|---|---|
| 196 that a scene can express, judged by the first measurement | 70 | 16 | 49 | 37 | 23 | 1 |
| 784 that it cannot | 0 | 0 | 42 | 351 | 388 | 3 |

All 86 results in the first two columns were also compared by eye; none was wrong. The import was improved on these same
figures, so new ones may do somewhat worse. The figures themselves are not part of this package.

On 29 December 2026, with curves, areas, loops and right angles, the import was tried on 334 figures from 94 recent arXiv
papers (30 of them graph theory). These are ordinary figures of papers, not chosen for what a scene can express:

| | matched | only the arrowheads differ | approximate | only partly | no usable scene |
|---|---|---|---|---|---|
| before these features | 10 | 1 | 97 | 105 | 121 |
| with them | 52 | 8 | 119 | 109 | 46 |
| 1 January 2027: free directions, handles, turned texts, gaps, opacity | 135 | 47 | 111 | 24 | 17 |

The matched ones were also compared by eye, side by side at small size; none looked different. The import was improved on these same figures.
So it was also tried on figures that it had not seen: 38 figures from 12 papers on algebraic geometry, measured with the old version first and not used for the improvements.

| 38 new figures | matched | only the arrowheads differ | approximate | only partly | no usable scene |
|---|---|---|---|---|---|
| version of 29 December | 6 | 8 | 6 | 17 | 1 |
| version of 1 January | 8 | 16 | 9 | 5 | 0 |

That is a small sample. The most frequent remaining differences are arrowheads of another size, fonts of the paper, and dash patterns.

## Tests

```bash
python3 -m unittest discover -s tests -t .        # about 6 minutes; parts are skipped without TeX, node or jsonschema
python3 tests/e2e_studio.py                       # the editor in a real browser (needs playwright and Chrome)
python3 tests/e2e_full.py                         # browser + server + TeX + local model, nothing faked
python3 tests/bench_llm.py                        # import benchmark on tests/corpus
```

## Scene format

* Lengths: **millimetres** with at most two decimals, y up. Colours: `#RRGGBB`, upper case.
* `pad` (inner sep), `rounded` and the gaps are in points, angles in degrees, `opacity` in percent; `width` is a TikZ name such as `thick`, or points where no name fits. At most two decimals.
* Optional fields are **omitted** when they equal the TikZ default.
* Labels are raw TeX.
* A bent edge may span at most about 35 cm per axis: beyond that TikZ itself stops with "Dimension too large".

## Related tools

* [TikZ Editor](https://tikz.dev/editor/) by Dominik Peters: a full visual editor with its own TikZ reader. It edits existing code in place and covers much more of TikZ. If you need a general editor, start there.
* [TikZiT](https://tikzit.github.io/): graphs and string diagrams, stored as a subset of TikZ.
* [quiver](https://q.uiver.app/): commutative diagrams, exported to `tikz-cd`.

TikZ Studio is smaller. What it does differently: it asks TeX for the real geometry instead of parsing TikZ, and it compares pictures before it says that an import is right.

## Next

* a systematic test on Windows with WSL
* figures from more fields, above all low-dimensional topology

## Licence

[MIT](LICENSE). Built by Hamed Khalilian with Claude as coding partner.
