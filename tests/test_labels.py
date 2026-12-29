"""Labels that TeX sets for the canvas."""
import os
import shutil
import unittest

from tikzscene import labels

BLACK, WHITE = "#000000", "#FFFFFF"


@unittest.skipUnless(shutil.which(os.environ.get("TIKZ_PDFLATEX", "pdflatex")), "needs pdflatex")
class Typeset(unittest.TestCase):
    def test_sizes_are_those_of_tex(self):
        x, box = labels.typeset([("x", BLACK, WHITE), (r"\parbox{30mm}{\centering a\\b}", BLACK, WHITE)])
        self.assertAlmostEqual(x["w"], 5.2778, 3)          # cmr10
        self.assertAlmostEqual(x["h"], 4.3055, 3)
        self.assertAlmostEqual(box["w"], 85.358, 2)        # 30 mm

    def test_a_broken_label_costs_only_itself(self):
        got = labels.typeset([("ok", BLACK, WHITE), (r"\nosuchmacro", BLACK, WHITE), ("{", BLACK, WHITE),
                              ("fine", BLACK, WHITE)])
        self.assertEqual([g is not None for g in got], [True, False, False, True])

    def test_order_and_repetition(self):
        got = labels.typeset([("i", BLACK, WHITE), ("WWW", BLACK, WHITE), ("i", BLACK, WHITE)])
        self.assertEqual(got[0], got[2])
        self.assertGreater(got[1]["w"], got[0]["w"])

    def test_files_stay_closed(self):
        self.assertEqual(labels.typeset([(r"\input{/etc/passwd}", BLACK, WHITE)]), [None])
