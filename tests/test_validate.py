"""Step 1: the contract. Invalid scenes are rejected, foreign TikZ is refused,
and the JSON Schema agrees with model.validate wherever it can."""
import json
import random
import unittest
from pathlib import Path

from tikzscene import SCHEMA_PATH, NotOurDialect, SceneError, from_tikz, validate
from tikzscene.model import BEGIN, END
from tests import gen

FIX = Path(__file__).parent / "fixtures"


def fixture():
    return json.loads((FIX / "flowchart.json").read_text(encoding="utf-8"))


# (name, layer that must catch it, mutation of the fixture)
#   "schema"   -- the JSON Schema and model.validate both reject it
#   "semantic" -- only model.validate: schemas check shape, not meaning
#   "json-int" -- JSON Schema (draft-06+) calls 3.0 an integer, Python keeps
#                 it a float; model.validate rejects, the schema does not
CASES = [
    ("unknown field", "schema", lambda s: s["nodes"][0].update(colour="#FFFFFF")),
    ("lower-case hex", "schema", lambda s: s["nodes"][0].update(fill="#1f3a5f")),
    ("default text colour stored", "schema", lambda s: s["nodes"][1].update(textcolor="#000000")),
    ("zero bend stored", "schema", lambda s: s["edges"][0].update(bend=0)),
    ("coordinate out of range", "schema", lambda s: s["nodes"][0].update(x=5000)),
    ("boolean coordinate", "schema", lambda s: s["nodes"][0].update(x=True)),
    ("width without draw", "schema", lambda s: s["nodes"][2].pop("draw")),
    ("rounded ellipse", "schema", lambda s: s["nodes"][2].update(rounded=True)),
    ("default aspect stored", "schema", lambda s: s["nodes"][0].update(shape="diamond", rounded=None) or s["nodes"][0].pop("rounded") or s["nodes"][0].update(aspect=10)),
    ("aspect of a rectangle", "schema", lambda s: s["nodes"][0].update(aspect=20)),
    ("middle position stored", "schema", lambda s: s["edges"][0].update(label="x", pos=50)),
    ("position without a label", "schema", lambda s: s["edges"][0].pop("label", 0) and None or s["edges"][0].update(pos=30)),
    ("empty label", "schema", lambda s: s["nodes"][0].update(label="")),
    ("line separator in label", "schema", lambda s: s["nodes"][0].update(label="a\u2028b")),
    ("next-line character in label", "schema", lambda s: s["nodes"][0].update(label="a\x85b")),
    ("lone surrogate in label", "semantic", lambda s: s["nodes"][0].update(label="a\ud800")),
    ("dangling edge", "semantic", lambda s: s["edges"].append({"from": "start", "to": "ghost"})),
    ("duplicate id", "semantic", lambda s: s["nodes"][1].update(id="start")),
    ("loop without a side", "semantic", lambda s: s["edges"].append({"from": "calc", "to": "calc"})),
    ("loop between two nodes", "semantic", lambda s: s["edges"][0].update(loop="above") or s["edges"][0].pop("bend", 0)),
    ("bent loop", "schema", lambda s: s["edges"].append({"from": "calc", "to": "calc", "loop": "left", "bend": 30})),
    ("loop to the north", "schema", lambda s: s["edges"].append({"from": "calc", "to": "calc", "loop": "north"})),
    ("bent right angle", "schema", lambda s: s["edges"][0].update(route="-|", bend=20)),
    ("named width as a number", "schema", lambda s: s["edges"][0].update(width=0.8)),
    ("default width as a number", "schema", lambda s: s["edges"][0].update(width=0.4)),
    ("width too large", "schema", lambda s: s["edges"][0].update(width=21)),
    ("width with three decimals", "semantic", lambda s: s["edges"][0].update(width=0.655)),
    ("coordinate with three decimals", "semantic", lambda s: s["nodes"][0].update(x=1.234)),
    ("dashes without a border", "schema", lambda s: s["nodes"][2].pop("draw") and s["nodes"][2].pop("width", 0) and None or s["nodes"][2].update(dashed=True)),
    ("two kinds of dashes", "schema", lambda s: s["nodes"][2].update(dashed=True, dash="dotted")),
    ("double line without a border", "schema", lambda s: s["nodes"][0].update(double=True) or [s["nodes"][0].pop(f, 0) for f in ("draw", "width")]),
    ("turned by nothing", "schema", lambda s: s["nodes"][0].update(rotate=0)),
    ("turned to the other half circle", "schema", lambda s: s["nodes"][0].update(rotate=-180)),
    ("scale one stored", "schema", lambda s: s["nodes"][0].update(scale=1)),
    ("scale beyond TeX's numbers", "schema", lambda s: s["nodes"][0].update(scale=0.1)),
    ("default corners as a number", "schema", lambda s: s["nodes"][0].update(shape="rectangle", rounded=4)),
    ("opacity without a fill", "schema", lambda s: s["nodes"][0].update(opacity=30) or s["nodes"][0].pop("fill", 0)),
    ("opacity one hundred", "schema", lambda s: s["nodes"][0].update(fill="#FFFFFF", opacity=100)),
    ("out without in", "schema", lambda s: s["edges"].append({"from": "start", "to": "calc", "out": 30})),
    ("out and a bend", "schema", lambda s: s["edges"].append({"from": "start", "to": "calc", "out": 30, "in": 90, "bend": 20})),
    ("looseness of a straight line", "schema", lambda s: s["edges"].append({"from": "start", "to": "calc", "loose": 2})),
    ("default looseness stored", "semantic", lambda s: s["edges"].append({"from": "start", "to": "calc", "bend": 20, "loose": 1})),
    ("default looseness of a loop stored", "semantic", lambda s: s["edges"].append({"from": "calc", "to": "calc", "loop": "left", "loose": 8})),
    ("loose curve beyond TikZ's reach", "semantic", lambda s: s["edges"].append({"from": "start", "to": "calc", "out": 0, "in": 90, "loose": 10}) or s["nodes"][0].update(x=-200)),
    ("corners of a straight line", "schema", lambda s: s["edges"].append({"from": "start", "to": "calc", "rounded": True})),
    ("faded label", "schema", lambda s: s["edges"].append({"from": "start", "to": "calc", "opacity": 30, "label": "x"})),
    ("place without a label", "schema", lambda s: s["edges"].append({"from": "start", "to": "calc", "place": "above"})),
    ("place in a corner", "schema", lambda s: s["edges"].append({"from": "start", "to": "calc", "label": "x", "place": "above left"})),
    ("no gap stored", "schema", lambda s: s["edges"][0].update(gapend=0)),
    ("no handles at all", "schema", lambda s: s.update(curves=[{"points": [[0, 0], [9, 9]], "draw": "#000000", "handles": [None]}])),
    ("too many handles", "semantic", lambda s: s.update(curves=[{"points": [[0, 0], [9, 9]], "draw": "#000000", "handles": [[1, 1, 2, 2], None]}])),
    ("handles and a tension", "schema", lambda s: s.update(curves=[{"points": [[0, 0], [9, 9]], "draw": "#000000", "handles": [[1, 1, 2, 2]], "tension": 5}])),
    ("corners of a smooth curve", "schema", lambda s: s.update(curves=[{"points": [[0, 0], [9, 9]], "draw": "#000000", "rounded": True}])),
    ("unbalanced braces", "semantic", lambda s: s["nodes"][0].update(label="a{b")),
    ("unescaped percent", "semantic", lambda s: s["nodes"][0].update(label="50%")),
    ("curve beyond TikZ's reach", "semantic", lambda s: s["nodes"][4].update(x=450)),
    ("float coordinate", "json-int", lambda s: s["nodes"][0].update(x=3.0)),
]

FOREIGN = [
    r"\draw (0,0) circle (1);",
    "\\begin{tikzpicture}\n\\draw (0,0) -- (1,1);\n\\end{tikzpicture}",
    BEGIN + "\n  \\node[red] (a) at (0,0) {x};\n" + END,
    BEGIN + "\n  \\foreach \\i in {1,2} \\node (n\\i) at (\\i,0) {};\n" + END,
    BEGIN + "\n  \\node (a) at (0,0) {x};\n  \\node (b) at (1,0) {y};\n"
            "  \\draw (a) -- (b) -- (a);\n" + END,
    BEGIN + "\n  \\node[draw=c123456] (a) at (0,0) {x};\n" + END,
    BEGIN + "\n  \\node (a) at (0.2505,0) {x};\n" + END,
    BEGIN + "\n  \\node[minimum width=1e999999cm] (a) at (0,0) {x};\n" + END,
    BEGIN + "\n  \\node[rotate=a] (a) at (0,0) {x};\n" + END,
    BEGIN + "\n  \\node[fill=black, fill opacity=0.3] (a) at (0,0) {x};\n" + END,
    BEGIN + "\n  \\draw (0,0) .. controls (1,1) .. (2,0);\n" + END,
    BEGIN + "\n  \\node (a) at (0,0) {x};\n  \\node (b) at (1,0) {y};\n  \\draw (a) to[in=3, out=4] (b);\n" + END,
]


class Validation(unittest.TestCase):
    def test_fixture_is_valid(self):
        validate(fixture())

    def test_random_scenes_are_valid(self):
        for seed in range(300):
            with self.subTest(seed=seed):
                validate(gen.scene(random.Random(seed)))
                validate(gen.near(random.Random(seed)))

    def test_every_bad_case_is_rejected(self):
        for name, _, mutate in CASES:
            s = fixture()
            mutate(s)
            with self.subTest(name), self.assertRaises(SceneError):
                validate(s)

    def test_all_problems_are_reported_at_once(self):
        s = fixture()
        s["nodes"][0]["fill"] = "#1f3a5f"
        s["nodes"][1]["label"] = "50%"
        with self.assertRaises(SceneError) as cm:
            validate(s)
        self.assertEqual(len(cm.exception.problems), 2)


class Dialect(unittest.TestCase):
    def test_foreign_tikz_is_refused(self):
        for src in FOREIGN:
            with self.subTest(src=src), self.assertRaises(NotOurDialect):
                from_tikz(src)

    def test_dialect_shaped_but_invalid_is_a_scene_error(self):
        src = (BEGIN + "\n  \\node (a) at (0,0) {x};\n  \\node (b) at (1,0) {y};\n"
               "  \\draw (a) to[bend left=0] (b);\n" + END)
        with self.assertRaises(SceneError):
            from_tikz(src)


try:
    import jsonschema
except ImportError:
    jsonschema = None


@unittest.skipIf(jsonschema is None, "jsonschema not installed: differential test skipped")
class SchemaAgreesWithValidator(unittest.TestCase):
    """Differential test: two implementations of one spec, same inputs,
    every disagreement is either a bug or a documented layer boundary."""

    def setUp(self):
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        jsonschema.Draft7Validator.check_schema(schema)
        self.v = jsonschema.Draft7Validator(schema)

    def test_valid_scenes_pass_the_schema_too(self):
        for seed in range(300):
            s = gen.scene(random.Random(seed))
            with self.subTest(seed=seed):
                self.assertEqual([e.message for e in self.v.iter_errors(s)], [])

    def test_each_case_is_caught_by_the_expected_layer(self):
        for name, layer, mutate in CASES:
            s = fixture()
            mutate(s)
            with self.subTest(name):
                self.assertEqual(self.v.is_valid(s), layer != "schema")


if __name__ == "__main__":
    unittest.main()
