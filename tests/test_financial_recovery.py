"""Fictional word geometry and pixel evidence for the financial supplement."""
import unittest

import numpy as np

from insurance_rag.pdf_reader.financial_worker import marks
from insurance_rag.pdf_reader.financial_recovery import cell_check, table_anchor, results, sentence_check


def word(text, x, y, width=12):
    box = [x, y, x+width, y+10]
    return dict(text=text, line=[0, y], box=box, ocr=dict(box=box, confidence=1, text=text),
                print=dict(status="clear"))


def cell(text):
    return dict(text=text, status="read", kind="number")


class RecoveryTests(unittest.TestCase):
    def test_raster_sign_decimal_and_colour(self):
        rgb = np.full((48, 80, 3), 255, dtype=np.uint8)
        rgb[8:40, 30:38] = 0
        rgb[8:40, 53:61] = 0
        rgb[35:40, 43:48] = 0
        self.assertEqual(marks(rgb, "1.1", 25), "clear")
        rgb[23:26, 11:23] = 0
        self.assertEqual(marks(rgb, "1.1", 25), "sign_gutter")
        self.assertEqual(marks(rgb, "-1.1", 10), "clear")
        rgb[35:40, 43:48] = 255
        self.assertNotEqual(marks(rgb, "-1.1", 10), "clear")
        rgb[35:40, 43:48] = [210, 0, 0]
        self.assertEqual(marks(rgb, "-1.1", 10), "colour")

    def test_table_requires_title_header_unit_position_and_three_readings(self):
        grid = dict(ref="example", title="Orchard", columns=[cell("Yield"), cell("FY24")], notes=[])
        rows = [[cell("Margin (%)"), cell("1.1")]]
        words = [word("Orchard", 10, 10), word("FY24", 100, 30), word("Margin", 10, 47),
                 word("(%)", 25, 47), word("1.1", 100, 47)]

        def test_cell():
            return cell_check(words, table_anchor(words, grid), grid, rows, 0, 1)
        self.assertEqual(test_cell()["value"]["text"], "1.1")
        words[-1]["ocr"]["text"] = "11"
        self.assertEqual(test_cell(), "value_ocr")
        words[-1]["ocr"]["text"] = "1.1"
        words[-1]["print"]["status"] = "decimal"
        self.assertEqual(test_cell(), "decimal")
        words.append(word("Parent", 100, 21))
        self.assertEqual(test_cell(), "extra_header_or_note")
        rows[0][1]["text"] = "1,250"
        self.assertEqual(test_cell(), "grouping")

    def test_unique_header_row_despite_year_in_body(self):
        grid = dict(title="Orchard", columns=[cell("Fruit"), cell("FY23"), cell("FY24")], notes=[])
        words = [word("Orchard", 10, 10), word("FY23", 70, 30), word("FY24", 100, 30),
                 word("FY24", 100, 70)]
        self.assertIsInstance(table_anchor(words, grid), tuple)
        words.append(word("FY23", 70, 70))
        self.assertEqual(table_anchor(words, grid), "header_path")

    def test_conflicting_signed_column(self):
        rows = [[cell("Growth (%)"), cell("10")], [cell("Yield (%)"), cell("-5")]]
        self.assertEqual(cell_check([], None, {}, rows, 0, 1), "mixed_sign")

    def test_sentence_location(self):
        text = "Orchards grew by 17 per cent in spring."
        words = [word(t, 15*i, 10) for i, t in enumerate(text.split())]
        sentence = dict(start=0, end=len(text), lines=[dict(box=[0, .1, 1, .2])], literals=[])
        page = dict(width=150, height=100)
        self.assertIn("words", sentence_check(words, dict(text=text), sentence, page))
        sentence["lines"][0]["box"] = [0, .4, 1, .5]
        self.assertEqual(sentence_check(words, dict(text=text), sentence, page), "sentence_position")

    def test_gain_counts(self):
        totals = results([dict(previous=False, cells=[1, 2], sentences=[]),
                          dict(previous=True, cells=[], sentences=[1, 2])])
        self.assertEqual((totals["new_chunks"], totals["existing_enriched"], totals["cells"]), (1, 1, 2))
