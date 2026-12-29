"""Not a unit test: the corpus against the real local model, minutes per file.

    python tests/bench_llm.py [--model M] [--held-out] [--no-draft] [--attempts N]
                              [--save DIR] [file.tex ...]

Files called h*.tex are held out: they are never run while a prompt is being
tuned, only at the end with --held-out. The first line of each file says what
should come out if every label is read correctly: `matched`; `arrowheads`
(approximate, and only the style of the arrowheads differs; `matched` would be
wrong); `approximate`; or
`not-matched` for a picture that a scene cannot express (approximate and
render-only are then both right; matched would be a bug in the oracle)."""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tikzscene.importer import import_tikz  # noqa: E402
from tikzscene.llm import OllamaClient  # noqa: E402
from tikzscene.render import RenderError  # noqa: E402

CORPUS = Path(__file__).parent / "corpus"


class Recorder:
    """Passes everything through; keeps the raw answers and the time they took."""

    def __init__(self, client):
        self.client, self.answers, self.seconds = client, [], 0.0

    def complete(self, messages, schema):
        t = time.monotonic()
        try:
            self.answers.append(self.client.complete(messages, schema))
        finally:
            self.seconds += time.monotonic() - t
        return self.answers[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*", type=Path)
    ap.add_argument("--model")
    ap.add_argument("--held-out", action="store_true")
    ap.add_argument("--no-draft", action="store_true", help="do not let TeX measure the picture")
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=1200)
    ap.add_argument("--save", type=Path, help="write answers and details here")
    a = ap.parse_args()
    client = OllamaClient(model=a.model, timeout=a.timeout)
    ok, why = client.available()
    if not ok:
        sys.exit(why)
    files = a.files or sorted(f for f in CORPUS.glob("*.tex")
                              if f.name.startswith("h") == a.held_out)
    probe = (lambda document: None) if a.no_draft else None
    print(f"model {client.model}, {'without' if a.no_draft else 'with'} the compiler's draft")
    row = "{:26} {:12} {:12} {:>3} {:>6} {:>6} {:>4}  {}"
    print(row.format("file", "expected", "status", "try", "score", "sec", "LLM", "first problem"), flush=True)
    good = 0
    for f in files:
        src = f.read_text(encoding="utf-8")
        expected = src.split("expected:", 1)[1].split()[0]
        rec, t = Recorder(client), time.monotonic()
        try:
            res = import_tikz(src, rec, a.attempts, probe=probe)
        except RenderError as exc:
            print(f"{f.name:26} the original does not compile: {exc}", flush=True)
            continue
        seconds = time.monotonic() - t
        status = "arrowheads" if any("arrowheads" in at for at in res.attempts) else res.status
        good += status in {"not-matched": ("approximate", "render-only")}.get(expected, (expected,))
        scores = [at["score"] for at in res.attempts if at["score"] is not None]
        problems = [p for at in res.attempts for p in at["problems"]]
        print(row.format(f.name, expected, status, len(res.attempts),
                         f"{min(scores):.3f}" if scores else "-", f"{seconds:.0f}",
                         f"{rec.seconds:.0f}", problems[0][:110].replace("\n", " ") if problems else ""), flush=True)
        if a.save:
            a.save.mkdir(parents=True, exist_ok=True)
            (a.save / (f.stem + ".json")).write_text(json.dumps(
                {"status": res.status, "message": res.message, "scene": res.scene,
                 "attempts": res.attempts, "answers": rec.answers}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{good} of {len(files)} as expected")


if __name__ == "__main__":
    main()
