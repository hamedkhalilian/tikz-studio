"""Step 2: the serializer is a pure function with an exact inverse.

    D(E(m)) == m      for every valid scene m          (E is injective)
    E(D(t)) == t      for every t that E produced     (follows from the first)
"""
import copy
import json
import os
import random
import unittest
from pathlib import Path

from tikzscene import NotOurDialect, SceneError, from_tikz, to_document, to_tikz
from tests import gen

FIX = Path(__file__).parent / "fixtures"
N = int(os.environ.get("TIKZ_PROPERTY_N", "500"))


def fixture():
    return json.loads((FIX / "flowchart.json").read_text(encoding="utf-8"))


class Golden(unittest.TestCase):
    """Approval test: any change to the output shows up as a diff to review.
    If the change is intended, regenerate flowchart.tex and commit it."""

    def test_flowchart_matches_approved_output(self):
        approved = (FIX / "flowchart.tex").read_text(encoding="utf-8")
        self.assertEqual(to_tikz(fixture()), approved)


class RoundTrip(unittest.TestCase):
    def test_fixture(self):
        s = fixture()
        self.assertEqual(from_tikz(to_tikz(s)), s)

    def test_d_after_e_is_identity(self):
        for seed in range(N):
            for make in (gen.scene, gen.near):
                s = make(random.Random(seed))
                with self.subTest(seed=seed, gen=make.__name__):
                    self.assertEqual(from_tikz(to_tikz(s)), s)

    def test_every_character_is_refused_or_survives(self):
        """Exhaustive over the BMP: random labels never found U+2028."""
        for lo in range(0, 0x10000, 64):
            for c in map(chr, range(lo, lo + 64)):
                s = {"version": 1, "edges": [], "nodes": [
                    {"id": "a", "shape": "circle", "x": 0, "y": 0, "label": f"x{c}y"}]}
                try:
                    t = to_tikz(s)
                except SceneError:
                    continue
                if from_tikz(t) != s:
                    self.fail(f"U+{ord(c):04X} is accepted but does not round-trip")

    def test_e_after_d_is_identity_on_the_image(self):
        for seed in range(N):
            t = to_tikz(gen.near(random.Random(seed)))
            with self.subTest(seed=seed):
                self.assertEqual(to_tikz(from_tikz(t)), t)


class Purity(unittest.TestCase):
    def test_no_side_effects_on_the_input(self):
        for seed in range(100):
            s = gen.scene(random.Random(seed))
            before = copy.deepcopy(s)
            to_tikz(s)
            self.assertEqual(s, before)

    def test_same_input_same_output(self):
        for seed in range(100):
            s = gen.scene(random.Random(seed))
            self.assertEqual(to_tikz(s), to_tikz(copy.deepcopy(s)))


class OwnDocument(unittest.TestCase):
    def test_the_file_we_write_is_read_back(self):
        scene = {"version": 1, "nodes": [{"id": "a", "shape": "rectangle", "x": 0, "y": 0}], "edges": []}
        self.assertEqual(from_tikz(to_document(scene)), scene)
        with self.assertRaises(NotOurDialect):       # any other preamble may change the picture
            from_tikz(to_document(scene).replace("arrows.meta", "calc"))


if __name__ == "__main__":
    unittest.main()
