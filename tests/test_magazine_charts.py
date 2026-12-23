"""Fictional chart anchors and locally generated pixels."""
from pathlib import Path
import unittest

import numpy as np

from insurance_rag.pdf_reader import chart_images as charts
from insurance_rag.pdf_reader.chart_images import Box, Gap


def grid(title, *rows):
    return dict(title=title, columns=[dict(text="Series"), dict(text="Value / labels")],
                rows=[[dict(text=a), dict(text=b)] for a, b in rows])


class ChartTests(unittest.TestCase):
    def test_scale_labels_are_not_data(self):
        chart = grid("Orchard returns", ("ROE", "40%"), ("ROCE", None), ("Periods", "FY19; FY21"))
        info = charts.metadata(chart)
        text = charts.search_text({"text": "ROE | 40%"}, info)
        self.assertIn("Axis labels · 40%", text)
        self.assertNotIn("ROE | 40%", text)
        self.assertEqual(info["periods"], ["FY19", "FY21"])

    def test_titled_crop_needs_unique_title_and_internal_periods(self):
        chart = grid("Fruit harvest", ("Periods", "FY21; FY22"))
        rules = [Box(30, 20, 470, 21), Box(30, 225, 230, 226)]
        labels = [("Fruit harvest", Box(30, 40, 140, 56)), ("FY21", Box(45, 190, 75, 202)),
                  ("FY22", Box(175, 190, 205, 202))]
        self.assertEqual(charts.fiscal(chart, labels, rules), [Box(20, 25, 240, 221)])
        for incomplete in (labels[:-1], labels + labels[:1]):
            with self.assertRaises(Gap):
                charts.fiscal(chart, incomplete, rules)

    def test_inset_needs_legends_not_prose_and_keeps_date_span(self):
        chart = grid("", ("Birch", "11; 21; 31; 41"), ("Oak", None), ("Dates", "May 2001; May 2020"))
        rules = [Box(30, 300, 265, 301), Box(30, 430, 500, 431)]
        anchors = [("Birch expanded", Box(20, 100, 110, 121)), ("• Birch", Box(30, 320, 100, 340)),
                   ("• Oak", Box(120, 320, 180, 340)), ("May 2001", Box(30, 395, 106, 410)),
                   ("May 2020", Box(400, 395, 500, 410)), ("11", Box(40, 360, 60, 380)),
                   ("21", Box(170, 352, 190, 372)), ("31", Box(330, 254, 350, 274)),
                   ("41", Box(420, 155, 440, 175))]
        self.assertEqual(charts.price(chart, anchors, rules),
                         [Box(20, 305, 508, 426), Box(265, 70, 508, 305)])
        with self.assertRaises(Gap):
            charts.price(chart, anchors[:1]+anchors[2:], rules)

    def test_reject_clipped_pixels_and_article_prose(self):
        rgb = np.full((100, 140, 3), 255, np.uint8)
        regions = [Box(10, 10, 120, 80)]
        with self.assertRaises(Gap):
            charts.crop(rgb, regions, [("Unrelated article", Box(15, 15, 90, 25))], "unrelatedarticle")
        rgb[10, 20] = 0
        with self.assertRaises(Gap):
            charts.crop(rgb, regions, [], "")

    def test_changed_file_and_wrong_record_refused(self):
        c = dict(chunk_id="c", grid=dict(ref="r"), pdf_page=3, page_digest="p", image_sha256="i")
        info = dict(chunk_id="c", ref="r", page=3, page_digest="p", image="i", png="a"*64,
                    proof=dict(image="i"))
        with self.assertRaisesRegex(ValueError, "metadata mismatch"):
            charts.validate(Path("."), c, dict(info, page=4))
        with self.assertRaisesRegex(ValueError, "Missing or changed"):
            charts.validate(Path("."), c, info)
