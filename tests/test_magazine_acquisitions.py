"""Fictional native acquisition columns in PDF points."""
import unittest

from insurance_rag.pdf_reader.acquisitions import extract, candidate


def word(text, centre, top, width=20):
    return dict(text=text, line=[centre, top], box=[centre-width/2, top, centre+width/2, top+8])


class AcquisitionTests(unittest.TestCase):
    def setUp(self):
        self.words = [word("Consideration", 60, 200, 60), word("(₹ cr)", 75, 210, 30),
                      word("Valuation", 70, 260, 40), word("(price-to-sales)", 60, 270, 60)]
        self.page = dict(page=3, width=400, blocks=[], text="", method="native", prior_ad=None,
                         classification=dict(action="keep_editorial", label="editorial", regions=[]),
                         flags=["figure_unresolved"], figures=[], structures=[])
        for x, name, year, price, y in [(260, "Birch", "2024", "3,450", 240),
                                       (150, "Ash", "2018", "615.5", 210)]:
            company = word(name, x, 145)
            self.words.extend([company, word(year, x, 120), word(price, x, y), word("3.5x", x, 265)])
            start = len(self.page["text"])
            self.page["text"] += name + "\n"
            self.page["blocks"].append(dict(id=name, lines=[dict(start=start, end=start+len(name),
                                                               box=company["box"])]))
        self.page["text"] += "Consideration\nValuation"

    def test_staggered_prices_repeated_multiple_and_source_boxes(self):
        grid = extract(self.page, self.words)
        self.assertEqual([[cell["text"] for cell in row] for row in grid["rows"]],
                         [["Ash", "2018", "615.5", "3.5x"], ["Birch", "2024", "3,450", "3.5x"]])
        self.assertEqual(grid["rows"][1][2]["evidence"][0]["box"], [250, 240, 270, 248])
        self.assertTrue(all(c["sign_unverified"] for row in grid["rows"] for c in row[1:]))

    def test_incomplete_ambiguous_or_misaligned(self):
        for extra in [word("-", 235, 240), word("650", 150, 225), word("45", 205, 211)]:
            self.assertIsNone(extract(self.page, self.words+[extra]))
        for i in range(len(self.words)):
            self.assertIsNone(extract(self.page, self.words[:i]+self.words[i+1:]))
        for replacement in [word("1,23,456", 150, 210), word("100", 171, 210), word("-42", 150, 210)]:
            self.assertIsNone(extract(self.page, self.words[:-2]+[replacement,self.words[-1]]))

    def test_only_unresolved_editorial_pages(self):
        self.assertTrue(candidate(self.page))
        for change in [dict(prior_ad=True), dict(method="openai_vision"), dict(figures=[{}]), dict(flags=[])]:
            self.assertFalse(candidate(dict(self.page, **change)))
        self.page["classification"]["regions"] = [{"box": [0, 0, 1, 2]}]
        self.assertFalse(candidate(self.page))
